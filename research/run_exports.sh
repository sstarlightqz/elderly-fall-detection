set -e
cd /home/claude/efd/research
for v in onnx:export/yolov8n-pose.onnx ov_fp32:export/yolov8n-pose_openvino_model ov_int8:export/yolov8n-pose_int8_openvino_model; do
  n=${v%%:*}; m=${v#*:}
  mkdir -p cache/pose_$n
  EFD_ONLY=$PWD/test_clips.txt EFD_PROCS=2 EFD_CACHE=pose_$n EFD_RGB_ONLY=1 EFD_MODEL=$PWD/$m python3 extract_full_pose.py > extract_$n.log 2>&1
  echo "finished $n"
done
