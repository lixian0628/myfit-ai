import base64
import json
import mimetypes
import os
import struct
import tempfile
import traceback
import zlib
import httpx
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from gradio_client import Client, handle_file

app = Flask(__name__)
CORS(app)

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
idm_client = None


def check_token():
    if not HF_TOKEN or HF_TOKEN == "hf_你的Token":
        raise ValueError("尚未設定有效的 HF_TOKEN，請在啟動指令中填入你的 Hugging Face Token。")


def get_idm_client():
    global idm_client
    check_token()
    if idm_client is None:
        idm_client = Client("yisol/IDM-VTON", hf_token=HF_TOKEN)
    return idm_client


def write_png(width, height, raw_bytes):
    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw_bytes)) + chunk(b"IEND", b"")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    tmp.write(png)
    tmp.close()
    return tmp.name


def create_lower_mask_png(cloth_type):
    w, h = 768, 1024
    black_row = b"\x00" + (b"\x00\x00\x00" * w)
    white_row = b"\x00" + (b"\x00\x00\x00" * 160) + (b"\xff\xff\xff" * 448) + (b"\x00\x00\x00" * 160)
    y_start = 240 if cloth_type == "overall" else 470
    raw = b"".join(white_row if y_start <= y <= 960 else black_row for y in range(h))
    return write_png(w, h, raw)


def save_base64_to_temp(data_url, suffix=".png"):
    if "," in data_url:
        header, encoded = data_url.split(",", 1)
        if "jpeg" in header or "jpg" in header:
            suffix = ".jpg"
        elif "webp" in header:
            suffix = ".webp"
    else:
        encoded = data_url
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(base64.b64decode(encoded))
    tmp.close()
    return tmp.name


def detect_cloth_type(data):
    cat = (data.get("category") or "").lower()
    des = (data.get("garment_des") or "").lower()
    if cat in ("pants", "skirt") or any(k in des for k in ("lower body", "pants", "trousers", "skirt", "褲", "裙")):
        return "lower"
    if cat == "dress" or any(k in des for k in ("full body dress", "dress", "洋裝")):
        return "overall"
    return "upper"


def run_leffa_http(person_path, garment_path, cloth_type):
    check_token()
    base = "https://franciszzj-leffa.hf.space"
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "X-HF-Authorization": f"Bearer {HF_TOKEN}",
    }
    vt_garment = "dresses" if cloth_type == "overall" else "lower_body"

    with httpx.Client(timeout=180.0, follow_redirects=True) as http:
        info_res = http.get(f"{base}/gradio_api/info", headers=headers)
        info_res.raise_for_status()
        info_json = info_res.json()

        ep_name = None
        ep_params = []
        for name, detail in (info_json.get("named_endpoints") or {}).items():
            params = detail.get("parameters", [])
            p_names = [(p.get("parameter_name") or "").lower() for p in params]
            if any("garment_type" in n or "model_type" in n for n in p_names):
                ep_name = name.lstrip("/")
                ep_params = params
                break

        if not ep_name:
            raise RuntimeError("找不到 Leffa 虛擬試穿端點")
        print(f"已連線 Leffa 端點：/{ep_name}（模式：{vt_garment}）")

        def upload_one(path):
            mime = mimetypes.guess_type(path)[0] or "image/jpeg"
            with open(path, "rb") as f:
                r = http.post(
                    f"{base}/gradio_api/upload",
                    headers=headers,
                    files={"files": (os.path.basename(path), f, mime)},
                )
            r.raise_for_status()
            up = r.json()
            p = up[0] if isinstance(up, list) else up
            return {"path": p, "meta": {"_type": "gradio.FileData"}}

        p_file = upload_one(person_path)
        g_file = upload_one(garment_path)

        data_args = []
        for idx, p in enumerate(ep_params):
            pn = (p.get("parameter_name") or "").lower()
            if idx == 0 or "src" in pn:
                data_args.append(p_file)
            elif idx == 1 or "ref_image" in pn or "cloth" in pn:
                data_args.append(g_file)
            elif "model_type" in pn:
                data_args.append("dress_code")
            elif "garment_type" in pn:
                data_args.append(vt_garment)
            elif "acceleration" in pn:
                data_args.append(False)
            elif "step" in pn:
                data_args.append(30)
            elif "scale" in pn:
                data_args.append(2.5)
            elif "seed" in pn:
                data_args.append(42)
            elif "repaint" in pn or "preprocess" in pn:
                data_args.append(False)
            else:
                data_args.append(p.get("parameter_default"))

        call_res = http.post(f"{base}/gradio_api/call/{ep_name}", headers=headers, json={"data": data_args})
        call_res.raise_for_status()
        event_id = call_res.json().get("event_id")
        if not event_id:
            raise RuntimeError(f"Leffa 未回傳 event_id: {call_res.text}")

        cur_event = None
        result_data = None
        with http.stream("GET", f"{base}/gradio_api/call/{ep_name}/{event_id}", headers=headers) as sse:
            sse.raise_for_status()
            for line in sse.iter_lines():
                if not line:
                    continue
                if line.startswith("event:"):
                    cur_event = line[6:].strip()
                elif line.startswith("data:"):
                    raw_d = line[5:].strip()
                    if cur_event == "error":
                        raise RuntimeError(f"Leffa 執行錯誤：{raw_d}")
                    if cur_event == "complete":
                        result_data = json.loads(raw_d)
                        break

        if not result_data:
            raise RuntimeError("Leffa 未回傳結果（可能排隊逾時或額度已滿）")

        out_item = result_data[0] if isinstance(result_data, list) else result_data
        if isinstance(out_item, dict):
            if out_item.get("path"):
                img_url = f"{base}/gradio_api/file={out_item['path']}"
            else:
                img_url = out_item.get("url", "")
        else:
            img_url = str(out_item)
            if not img_url.startswith("http"):
                img_url = f"{base}/gradio_api/file={img_url}"

        if img_url.startswith("/"):
            img_url = base + img_url
        if "/file=" in img_url and "/gradio_api/file=" not in img_url:
            img_url = base + "/gradio_api/file=" + img_url.split("/file=", 1)[1]

        img_res = http.get(img_url, headers=headers)
        img_res.raise_for_status()
        return img_res.content


def run_idm_vton(person_path, garment_path, garment_des, cloth_type):
    vton_client = get_idm_client()
    if cloth_type in ("lower", "overall"):
        mask_path = create_lower_mask_png(cloth_type)
        try:
            result = vton_client.predict(
                dict={"background": handle_file(person_path), "layers": [handle_file(mask_path)], "composite": None},
                garm_img=handle_file(garment_path),
                garment_des=garment_des,
                is_checked=False,
                is_checked_crop=False,
                denoise_steps=30,
                seed=42,
                api_name="/tryon",
            )
        finally:
            if os.path.exists(mask_path):
                try:
                    os.remove(mask_path)
                except OSError:
                    pass
    else:
        result = vton_client.predict(
            dict={"background": handle_file(person_path), "layers": [], "composite": None},
            garm_img=handle_file(garment_path),
            garment_des=garment_des,
            is_checked=True,
            is_checked_crop=False,
            denoise_steps=30,
            seed=42,
            api_name="/tryon",
        )
    output_path = result[0] if isinstance(result, (list, tuple)) else result
    with open(output_path, "rb") as f:
        return f.read()


@app.route("/", methods=["GET"])
def index():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return send_file(os.path.join(base_dir, "MyFit-AI.html"))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "MyFit AI 雙模型轉接服務運行中"})


@app.route("/tryon", methods=["POST"])
def tryon():
    person_path = None
    garment_path = None
    try:
        data = request.get_json(silent=True) or {}
        person_b64 = data.get("person_image") or data.get("human_image") or data.get("person")
        garment_b64 = data.get("garment_image") or data.get("cloth_image") or data.get("garment")
        garment_des = data.get("garment_des") or "fashionable outfit"

        if not person_b64 or not garment_b64:
            return jsonify({"success": False, "error": "請提供人物照片與服裝照片"}), 400

        person_path = save_base64_to_temp(person_b64)
        garment_path = save_base64_to_temp(garment_b64)
        cloth_type = detect_cloth_type(data)

        if cloth_type in ("lower", "overall"):
            label = "下著褲裙" if cloth_type == "lower" else "連身洋裝"
            print(f"正在使用 Leffa 進行【{label}】AI 換裝，請稍候...")
            try:
                img_bytes = run_leffa_http(person_path, garment_path, cloth_type)
            except Exception as leffa_err:
                print(f"Leffa 暫時無法使用（{leffa_err}），改用 IDM-VTON 下半身遮罩備援...")
                img_bytes = run_idm_vton(person_path, garment_path, garment_des, cloth_type)
        else:
            print("正在使用 IDM-VTON 進行【上衣/外套】AI 換裝，請稍候...")
            img_bytes = run_idm_vton(person_path, garment_path, garment_des, cloth_type)

        result_b64 = base64.b64encode(img_bytes).decode("utf-8")
        print("換裝合成完成！")
        return jsonify({"success": True, "image": f"data:image/png;base64,{result_b64}"})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

    finally:
        for path in (person_path, garment_path):
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass


if __name__ == "__main__":
    if not HF_TOKEN or HF_TOKEN == "hf_你的Token":
        print("⚠️ 注意：你還沒有把 hf_你的Token 換成真正的 Hugging Face Token 喔！")
    print("MyFit AI 雙模型試穿轉接服務已啟動：http://127.0.0.1:5001/tryon")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5001)))
