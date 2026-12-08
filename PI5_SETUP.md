# ขั้นตอนทดสอบระบบ EFD บน Raspberry Pi 5

เป้าหมายรอบแรก: ให้ระบบรันบน Pi 5 ได้, วัด FPS ว่าถึง Gate G1 (≥10 FPS) หรือไม่ และทดสอบกับกล้องจริง

## 0. อุปกรณ์ที่ต้องมี

- Raspberry Pi 5 (แนะนำ RAM 8 GB, 4 GB ก็พอ)
- **Active Cooler** (พัดลมของ Pi 5) จำเป็นมาก ถ้าไม่มี CPU จะร้อนจนลดความเร็วตัวเองหลังรันไม่กี่นาที ตัวเลข FPS จะไม่น่าเชื่อถือ
- อะแดปเตอร์ไฟ 5V 5A (27W) ของ Pi 5
- microSD 32 GB ขึ้นไป (class A2) หรือ SSD ผ่าน M.2 HAT
- **กล้อง USB (UVC) สำหรับรอบแรก** เพราะโค้ดใช้ `cv2.VideoCapture(0)` ซึ่งใช้กับกล้อง USB ได้ทันที ส่วน Pi Camera Module (สายแพ CSI) บน Pi OS รุ่นใหม่ต้องผ่าน libcamera/picamera2 ซึ่ง OpenCV เปิดตรงๆ ไม่ได้ ต้องแก้ `Video_Capture_Module.py` ก่อน (ทำเป็นขั้นถัดไปได้)

## 1. ติดตั้งระบบปฏิบัติการ

1. ใช้ Raspberry Pi Imager ติดตั้ง **Raspberry Pi OS (64-bit) Bookworm** (ต้องเป็น 64-bit เท่านั้น PyTorch/OpenVINO ไม่มีรุ่น 32-bit)
2. ตั้งค่า Wi-Fi, ชื่อผู้ใช้ และเปิด SSH ในหน้าตั้งค่าของ Imager
3. บูตแล้วอัปเดต:
   ```bash
   sudo apt update && sudo apt full-upgrade -y
   sudo apt install -y python3-venv python3-pip libgl1 git
   sudo reboot
   ```

## 2. คัดลอกโปรเจคไปที่ Pi

คัดลอกโฟลเดอร์ `EFD-Project` (อย่างน้อย `system/`, `research/` และคลิปทดสอบสัก 3-5 คลิปจาก `dataset_vedio/`) ไปไว้ที่ `~/EFD-Project` ด้วย USB drive, `scp` หรือ git
ไม่ต้องคัดลอกไฟล์ zip ชุดข้อมูลขนาดใหญ่

## 3. สร้าง Python environment และติดตั้งไลบรารี

Pi OS Bookworm ไม่ให้ `pip install` ลงระบบโดยตรง จึงต้องใช้ venv:
```bash
cd ~/EFD-Project
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -U pip
pip install -r system/requirements.txt      # ultralytics จะดึง PyTorch รุ่น ARM64 มาเอง
pip install openvino onnxruntime ncnn        # สำหรับโมเดล export
```
ตรวจว่าใช้ได้: `python -c "import ultralytics, openvino; print('ok')"`
(ทุกครั้งที่เปิด terminal ใหม่ต้อง `source ~/EFD-Project/.venv/bin/activate` ก่อน)

## 4. แก้ `system/config.yaml` (สำคัญ)

```yaml
model:
  device: "cpu"        # เดิมเป็น "0" (GPU) Pi ไม่มี CUDA ถ้าไม่แก้จะ error
```
ยังไม่ต้องเปลี่ยน `weights_path` ในขั้นนี้ ให้วัดความเร็วก่อน

## 5. วัดความเร็วของแต่ละรูปแบบโมเดล

ถ้าอยากลอง NCNN (มักเร็วที่สุดบน ARM) ให้ export บน Pi ก่อน:
```bash
cd ~/EFD-Project/research
yolo export model=../system/models/yolov8n-pose.pt format=ncnn imgsz=320
mv ../system/models/yolov8n-pose_ncnn_model export/
```
จากนั้นวัด:
```bash
python speed_bench.py 4
```
สคริปต์จะวัด PyTorch, ONNX, OpenVINO INT8 และ NCNN (ข้ามตัวที่ไม่มีไฟล์) แล้วบันทึกผลที่ `speed_4t.json`
ระหว่างรัน ให้เปิดอีก terminal ดูอุณหภูมิ: `watch -n 2 vcgencmd measure_temp` (ควรต่ำกว่า 80°C)

**เกณฑ์:** ระบบรัน pose ที่ 9 ครั้ง/วินาที จึงต้องได้ไม่เกิน ~100 ms/เฟรม (≥10 FPS ตาม Gate G1) ควรมีเผื่อไว้ เพราะต้องอ่านกล้องและวาดภาพด้วย
บนเครื่อง cloud x86 ได้ PyTorch 30 ms, OpenVINO INT8 11-13 ms ส่วนบน Pi 5 จะช้ากว่านี้หลายเท่า ต้องวัดจริง
OpenVINO บน ARM ไม่ได้เร่ง INT8 ได้ดีเท่าบน Intel ถ้า NCNN หรือ ONNX เร็วกว่าก็ใช้ตัวนั้น

## 6. เลือกโมเดลที่เร็วที่สุดแล้วใส่ใน config

ตัวอย่างถ้า OpenVINO INT8 เร็วที่สุด:
```yaml
model:
  weights_path: "../research/export/yolov8n-pose_int8_openvino_model"
  device: "cpu"
```
(ถ้า NCNN เร็วที่สุด ใช้ `"../research/export/yolov8n-pose_ncnn_model"`)
ถ้าเปลี่ยนโมเดลจาก PyTorch ให้รันข้อ 7 ทดสอบความแม่นยำด้วยทุกครั้ง

## 7. ทดสอบกับไฟล์วิดีโอก่อน (ยังไม่ใช้กล้อง)

```bash
cd ~/EFD-Project/system
python main.py --source ../dataset_vedio/<โฟลเดอร์>/<คลิปล้ม>.mp4
```
- ต่อจอหรือใช้ VNC จะเห็นหน้าต่างวิดีโอพร้อม `FPS(infer)` มุมซ้ายบน และข้อความ FALL DETECTED เมื่อตรวจพบ
- ถ้าเข้าผ่าน SSH อย่างเดียว ใช้ `--no-display` แล้วดูผลจาก log, ภาพใน `snapshots/` และ `data/events.db`
- ลองทั้งคลิปล้มและคลิปกิจวัตร อย่างละ 2-3 คลิป ผลควรตรงกับบนคอมพิวเตอร์
- ถ้าอยากยืนยันความแม่นยำเต็มชุด รัน `python evaluate.py` บน Pi ได้ แต่จะใช้เวลานาน (หลายชั่วโมง) ทำบนคอมพิวเตอร์แล้วเทียบเฉพาะบางคลิปก็พอ

## 8. ทดสอบกับกล้องจริง

1. เสียบกล้อง USB แล้วตรวจ: `ls /dev/video*` และ `v4l2-ctl --list-devices` (ติดตั้งด้วย `sudo apt install v4l-utils`)
2. รัน `python main.py` (ใช้ `source: 0` ใน config ถ้ากล้องไม่ใช่ `/dev/video0` ให้ใช้ `--source 1` หรือเลขที่ถูกต้อง)
3. **ติดกล้องตามคู่มือ Hardware:** สูงราว 2-2.4 ม. มองเฉียงลงทั้งห้อง ไม่ใช่มองตรงลงจากเพดาน (มุมเพดานระบบจับได้แค่ ~57%) และไม่ควรให้ทางเดินหลักพุ่งเข้าหากล้องตรงๆ เพราะการล้มเข้าหากล้องเป็นสาเหตุหลักที่ระบบพลาด
4. ทดสอบอย่างปลอดภัย: ให้คนอายุน้อยล้มบนเบาะ/ฟูก **ห้ามให้ผู้สูงอายุทดลองล้ม** ทำทั้งล้มด้านข้าง ล้มไปข้างหน้า และกิจวัตรที่อาจหลอกระบบ (นั่งลงเร็ว ก้มเก็บของ นอนบนโซฟา)
5. บันทึกผลทุกครั้ง: ล้มกี่ครั้ง จับได้กี่ครั้ง แจ้งเตือนผิดกี่ครั้ง และถ้าเป็นไปได้ อัดคลิปไว้ด้วย (ใช้เป็นข้อมูล R3 ต่อได้)

**ข้อควรระวัง:** ถ้าโมเดลประมวลผลช้ากว่า 9 ครั้ง/วินาที เมื่อใช้กล้องสด ภาพจะค้างในบัฟเฟอร์และการแจ้งเตือนจะช้าลงเรื่อยๆ ถ้า FPS(infer) ต่ำกว่า 9 ให้แจ้งผมเพื่อปรับโค้ดให้ทิ้งเฟรมเก่า

## 9. รันเป็นบริการทดสอบระยะยาว (สำหรับ Gate G2: 72 ชั่วโมง)

สร้าง `/etc/systemd/system/efd.service`:
```ini
[Unit]
Description=EFD fall detection
After=network-online.target

[Service]
User=<ชื่อผู้ใช้>
WorkingDirectory=/home/<ชื่อผู้ใช้>/EFD-Project/system
ExecStart=/home/<ชื่อผู้ใช้>/EFD-Project/.venv/bin/python main.py --no-display
Restart=always

[Install]
WantedBy=multi-user.target
```
แล้ว `sudo systemctl enable --now efd` ดู log ด้วย `journalctl -u efd -f`
ระหว่างรันยาว ให้เก็บอุณหภูมิ, การใช้ RAM และจำนวนการแจ้งเตือนผิดต่อวัน

## สิ่งที่ส่งกลับมาให้ผม

1. ไฟล์ `research/speed_4t.json` จาก Pi
2. อุณหภูมิสูงสุดระหว่างวัด
3. ผลทดสอบกล้องจริงในข้อ 8 (จำนวนล้ม/จับได้/แจ้งเตือนผิด)

ผมจะสรุปผลเทียบกับ Gate G1 และแก้โค้ดส่วนที่จำเป็น (เช่น รองรับ Pi Camera Module หรือทิ้งเฟรมเก่าในบัฟเฟอร์)
