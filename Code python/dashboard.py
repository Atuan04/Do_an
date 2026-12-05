import time
import threading
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import snap7
import streamlit as st

# ==================== CẤU HÌNH MẶC ĐỊNH ====================
DEFAULT_PLC_IP = "192.168.0.1"
RACK = 0
SLOT = 1
CAMERA_INDEX = 0

DEFAULT_MIN_THRESHOLD = 4000
DEFAULT_GRAY_THRESHOLD = 135
DEFAULT_SAT_THRESHOLD = 80

WARMUP_FRAMES = 20         # Bỏ qua 20 frame đầu để camera tự ổn định độ sáng
CONFIRM_FRAMES = 4         # 4 màu chuẩn xác nhận sau 4 frame (~0.12s)
ERROR_CONFIRM_FRAMES = 12  # Hàng lỗi đợi 12 frame (~0.36s) để tránh bắt nhầm viền trắng đầu phôi
EXIT_FRAMES = 3            # Vùng quét trống 3 frame liên tiếp mới nhả cờ đón phôi mới

COLOR_LABELS = {
    1: "Màu Đỏ",
    2: "Màu Nâu",
    3: "Màu Vàng",
    4: "Màu Xanh Lá",
    5: "Sản phẩm LỖI",
}


# ==================== LUỒNG XỬ LÝ NỀN (OPENCV + SNAP7) ====================
class SortingSystemWorker:
    def __init__(self, plc_ip=DEFAULT_PLC_IP, cam_index=CAMERA_INDEX):
        self.plc_ip = plc_ip
        self.cam_index = cam_index
        self.plc = snap7.client.Client()
        self.plc_lock = threading.Lock()
        self.data_lock = threading.Lock()

        self.plc_connected = False
        self.cam_connected = False
        self.last_error = ""

        # Tham số hiệu chuẩn (chỉnh trực tiếp được từ Sidebar)
        self.min_threshold = DEFAULT_MIN_THRESHOLD
        self.gray_threshold = DEFAULT_GRAY_THRESHOLD
        self.sat_threshold = DEFAULT_SAT_THRESHOLD

        # Dữ liệu dùng chung để Streamlit đọc và hiển thị
        self.latest_frame_rgb = None
        self.latest_mask_valid = None
        self.latest_mask_any = None
        self.last_area_valid = 0
        self.last_area_any = 0
        self.detected_status = "Đang khởi động camera..."
        self.current_color_id = 0
        self.system_run = False
        self.mode_auto = True
        self.counts = {
            "Đỏ": 0,
            "Nâu": 0,
            "Vàng": 0,
            "Xanh lá": 0,
            "Hàng lỗi": 0,
        }
        self.event_logs = []

        # Biến máy trạng thái chống nhiễu & chống gửi lặp
        self.is_object_in_roi = False
        self.pending_frames = 0
        self.empty_frames = 0
        self.running = True

        self.connect_plc(plc_ip)
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def connect_plc(self, plc_ip=None):
        if plc_ip:
            self.plc_ip = plc_ip
        with self.plc_lock:
            try:
                if self.plc.get_connected():
                    self.plc.disconnect()
            except Exception:
                pass

            try:
                self.plc.connect(self.plc_ip, RACK, SLOT)
                self.plc_connected = self.plc.get_connected()
                self.last_error = ""
            except Exception as e:
                self.plc_connected = False
                self.last_error = str(e)

    def send_signal_to_plc(self, color_id):
        if not self.plc_connected:
            key_map = {1: "Đỏ", 2: "Nâu", 3: "Vàng", 4: "Xanh lá", 5: "Hàng lỗi"}
            with self.data_lock:
                self.counts[key_map[color_id]] += 1
            return

        with self.plc_lock:
            try:
                data = bytearray(3)
                data[0] = (color_id >> 8) & 0xFF
                data[1] = color_id & 0xFF
                data[2] = 0x01  # Trigger_Read = TRUE (DB1.DBX2.0)
                self.plc.db_write(1, 0, data)
            except Exception as e:
                self.plc_connected = False
                self.last_error = f"Mất kết nối khi gửi dữ liệu xuống PLC: {e}"

    def read_plc_status(self):
        if not self.plc_connected:
            return
        with self.plc_lock:
            try:
                mb0 = self.plc.mb_read(0, 1)[0]
                mw_raw = self.plc.mb_read(10, 10)
                c_red = int.from_bytes(mw_raw[0:2], "big")
                c_brown = int.from_bytes(mw_raw[2:4], "big")
                c_yellow = int.from_bytes(mw_raw[4:6], "big")
                c_green = int.from_bytes(mw_raw[6:8], "big")
                c_error = int.from_bytes(mw_raw[8:10], "big")

                with self.data_lock:
                    self.system_run = bool(mb0 & 0x01)
                    self.mode_auto = bool(mb0 & 0x02)
                    self.counts["Đỏ"] = c_red
                    self.counts["Nâu"] = c_brown
                    self.counts["Vàng"] = c_yellow
                    self.counts["Xanh lá"] = c_green
                    self.counts["Hàng lỗi"] = c_error
            except Exception as e:
                self.plc_connected = False
                self.last_error = f"Mất kết nối khi đọc dữ liệu PLC: {e}"

    def set_mode_auto(self, enable_auto: bool):
        with self.data_lock:
            self.mode_auto = enable_auto
        if not self.plc_connected:
            return
        with self.plc_lock:
            try:
                mb0 = self.plc.mb_read(0, 1)[0]
                mb0 = (mb0 | 0x02) if enable_auto else (mb0 & ~0x02)
                self.plc.mb_write(0, 1, bytearray([mb0]))
            except Exception as e:
                self.last_error = f"Lỗi đổi chế độ: {e}"

    def reset_counters(self):
        with self.data_lock:
            for k in self.counts:
                self.counts[k] = 0
            self.event_logs.clear()
        if not self.plc_connected:
            return
        with self.plc_lock:
            try:
                self.plc.mb_write(10, 10, bytearray(10))
            except Exception as e:
                self.last_error = f"Lỗi đặt lại bộ đếm: {e}"

    def update_calibration(self, gray_thresh: int, sat_thresh: int, min_thresh: int):
        with self.data_lock:
            self.gray_threshold = gray_thresh
            self.sat_threshold = sat_thresh
            self.min_threshold = min_thresh

    def _add_log(self, color_id):
        now = datetime.now().strftime("%H:%M:%S")
        entry = {
            "Thời gian": now,
            "Mã phân loại": color_id,
            "Loại sản phẩm": COLOR_LABELS.get(color_id, "Không xác định"),
            "Trạng thái": "PLC Online" if self.plc_connected else "Mô phỏng",
        }
        with self.data_lock:
            self.event_logs.insert(0, entry)
            self.event_logs = self.event_logs[:50]

    def _open_camera(self):
        cap = cv2.VideoCapture(self.cam_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.cam_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return cap

    def _run_loop(self):
        cap = self._open_camera()
        self.cam_connected = cap.isOpened()
        last_plc_poll = 0.0
        last_plc_retry = 0.0
        frame_counter = 0
        fail_frames = 0
        kernel = np.ones((5, 5), np.uint8)

        while self.running:
            now = time.time()

            # Tự động kết nối lại PLC sau mỗi 3 giây nếu bị mất kết nối
            if not self.plc_connected:
                if now - last_plc_retry >= 3.0:
                    self.connect_plc()
                    last_plc_retry = now
            elif now - last_plc_poll >= 0.3:
                self.read_plc_status()
                last_plc_poll = now

            if not cap.isOpened():
                time.sleep(0.5)
                cap = self._open_camera()
                self.cam_connected = cap.isOpened()
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                fail_frames += 1
                if fail_frames >= 15:
                    cap.release()
                    time.sleep(0.5)
                    cap = self._open_camera()
                    self.cam_connected = cap.isOpened()
                    fail_frames = 0
                else:
                    time.sleep(0.05)
                continue

            fail_frames = 0
            frame_counter += 1
            height, width, _ = frame.shape
            roi_x1, roi_y1 = int(width * 0.3), int(height * 0.2)
            roi_x2, roi_y2 = int(width * 0.7), int(height * 0.8)

            roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
            roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
            hsv = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2HSV)

            with self.data_lock:
                min_thresh = self.min_threshold
                gray_thresh = self.gray_threshold
                sat_thresh = self.sat_threshold

            # Lọc 4 màu chuẩn (HSV): Đỏ (sáng gắt), Nâu (trầm/tối), Vàng, Xanh lá
            mask_red1 = cv2.inRange(hsv, np.array([0, 135, 185]), np.array([8, 255, 255]))
            mask_red2 = cv2.inRange(hsv, np.array([170, 135, 185]), np.array([179, 255, 255]))
            mask_red = cv2.bitwise_or(mask_red1, mask_red2)

            mask_brown1 = cv2.inRange(hsv, np.array([0, 65, 45]), np.array([8, 255, 180]))
            mask_brown2 = cv2.inRange(hsv, np.array([9, 65, 45]), np.array([22, 255, 225]))
            mask_brown = cv2.bitwise_or(mask_brown1, mask_brown2)

            mask_yellow = cv2.inRange(hsv, np.array([24, 65, 140]), np.array([36, 255, 255]))
            mask_green = cv2.inRange(hsv, np.array([36, 45, 45]), np.array([81, 255, 255]))

            # Lọc hàng lỗi: vật sáng hơn băng tải HOẶC vật có màu sắc khác nền đen/xám
            gray = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2GRAY)
            _, mask_bright = cv2.threshold(gray, gray_thresh, 255, cv2.THRESH_BINARY)
            mask_color_other = cv2.inRange(
                hsv, np.array([0, sat_thresh, 45]), np.array([179, 255, 255])
            )
            mask_any_raw = cv2.bitwise_or(mask_bright, mask_color_other)
            mask_any = cv2.morphologyEx(mask_any_raw, cv2.MORPH_OPEN, kernel)
            mask_any = cv2.morphologyEx(mask_any, cv2.MORPH_CLOSE, kernel)

            area_red = cv2.countNonZero(mask_red)
            area_brown = cv2.countNonZero(mask_brown)
            area_yellow = cv2.countNonZero(mask_yellow)
            area_green = cv2.countNonZero(mask_green)
            area_any = cv2.countNonZero(mask_any)

            max_valid = max(area_red, area_brown, area_yellow, area_green)
            exit_thresh = int(min_thresh * 0.4)

            detected_text = "Khong co san pham"
            color_id = 0

            if frame_counter <= WARMUP_FRAMES:
                detected_text = "Dang on dinh camera..."
            else:
                if max_valid > min_thresh:
                    if max_valid == area_red:
                        detected_text, color_id = "Mau Do (Loai 1)", 1
                    elif max_valid == area_brown:
                        detected_text, color_id = "Mau Nau (Loai 2)", 2
                    elif max_valid == area_yellow:
                        detected_text, color_id = "Mau Vang (Loai 3)", 3
                    elif max_valid == area_green:
                        detected_text, color_id = "Mau Xanh La (Loai 4)", 4
                elif area_any > min_thresh and max_valid < exit_thresh:
                    detected_text, color_id = "San pham LOI", 5

                if not self.is_object_in_roi:
                    if color_id != 0:
                        req_frames = ERROR_CONFIRM_FRAMES if color_id == 5 else CONFIRM_FRAMES
                        self.pending_frames += 1
                        if self.pending_frames >= req_frames:
                            self.send_signal_to_plc(color_id)
                            self._add_log(color_id)
                            self.is_object_in_roi = True
                            self.pending_frames = 0
                            self.empty_frames = 0
                    else:
                        self.pending_frames = 0
                else:
                    if max_valid < exit_thresh and area_any < exit_thresh:
                        self.empty_frames += 1
                        if self.empty_frames >= EXIT_FRAMES:
                            self.is_object_in_roi = False
                            self.empty_frames = 0
                    else:
                        self.empty_frames = 0

            cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (0, 255, 255), 2)
            text_color = (0, 0, 255) if color_id == 5 else (0, 255, 0)
            cv2.putText(
                frame,
                f"Trang thai: {detected_text}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                text_color,
                2,
            )

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mask_valid_all = cv2.bitwise_or(
                mask_red,
                cv2.bitwise_or(mask_brown, cv2.bitwise_or(mask_yellow, mask_green)),
            )

            with self.data_lock:
                self.latest_frame_rgb = frame_rgb
                self.latest_mask_valid = mask_valid_all
                self.latest_mask_any = mask_any
                self.last_area_valid = max_valid
                self.last_area_any = area_any
                self.detected_status = detected_text
                self.current_color_id = color_id

            time.sleep(0.03)  # ~30 FPS

        if cap is not None:
            cap.release()


@st.cache_resource
def get_worker():
    return SortingSystemWorker()


# ==================== GIAO DIỆN STREAMLIT ====================
st.set_page_config(
    page_title="Giám sát Hệ thống Phân loại Sản phẩm",
    layout="wide",
)

# Tắt hiệu ứng làm mờ tạm thời khi fragment làm mới để giao diện không bị chớp nháy
st.markdown(
    "<style>[data-stale='true'] { opacity: 1 !important; transition: none !important; }</style>",
    unsafe_allow_html=True,
)

worker = get_worker()

st.title("Hệ thống Giám sát Phân loại Sản phẩm Thông minh")

# --- THANH ĐIỀU KHIỂN BÊN TRÁI (SIDEBAR) ---
with st.sidebar:
    st.header("Cấu hình & Điều khiển")
    plc_ip_input = st.text_input("Địa chỉ IP PLC", value=worker.plc_ip)

    if st.button("Kết nối lại PLC", type="primary"):
        worker.connect_plc(plc_ip_input)
        if worker.plc_connected:
            st.success("Đã kết nối thành công với PLC!")
        else:
            st.error(f"Không kết nối được: {worker.last_error}")

    st.divider()
    mode_choice = st.radio(
        "Chế độ vận hành",
        options=["Tự động (AUTO)", "Bằng tay (MANUAL)"],
        index=0 if worker.mode_auto else 1,
    )
    if st.button("Áp dụng chế độ"):
        worker.set_mode_auto(mode_choice == "Tự động (AUTO)")
        st.toast(f"Đã chuyển sang chế độ {mode_choice}")

    st.divider()
    if st.button("Reset toàn bộ bộ đếm"):
        worker.reset_counters()
        st.toast("Đã đặt lại toàn bộ bộ đếm về 0")

    st.divider()
    st.subheader("Hiệu chuẩn nhận diện")
    gray_slider = st.slider(
        "Ngưỡng sáng lọc hàng lỗi",
        min_value=70,
        max_value=230,
        value=worker.gray_threshold,
        step=5,
        help="Tăng lên nếu băng tải trống bị phản quang gây báo lỗi nhầm.",
    )
    sat_slider = st.slider(
        "Ngưỡng độ đậm màu lọc lỗi",
        min_value=40,
        max_value=180,
        value=worker.sat_threshold,
        step=5,
        help="Giúp phát hiện phôi lỗi tối màu (như xanh dương, tím).",
    )
    min_area_slider = st.slider(
        "Ngưỡng diện tích tối thiểu (px)",
        min_value=1500,
        max_value=10000,
        value=worker.min_threshold,
        step=500,
    )
    worker.update_calibration(gray_slider, sat_slider, min_area_slider)

    show_mask = st.checkbox("Hiển thị ảnh mặt nạ nhị phân", value=False)


# --- KHỐI HIỂN THỊ THỜI GIAN THỰC (TỰ CẬP NHẬT MỖI 0.4S) ---
@st.fragment(run_every=0.4)
def render_live_dashboard():
    with worker.data_lock:
        frame = worker.latest_frame_rgb
        mask_valid = worker.latest_mask_valid
        mask_any = worker.latest_mask_any
        area_valid = worker.last_area_valid
        area_any = worker.last_area_any
        counts = dict(worker.counts)
        logs = list(worker.event_logs)
        plc_ok = worker.plc_connected
        sys_run = worker.system_run
        mode_auto = worker.mode_auto
        err_msg = worker.last_error

    # Hàng trạng thái kết nối
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Kết nối PLC", "ONLINE" if plc_ok else "OFFLINE (Mô phỏng)")
    s2.metric("Trạng thái băng tải", "ĐANG CHẠY" if sys_run else "ĐANG DỪNG")
    s3.metric("Chế độ vận hành", "TỰ ĐỘNG" if mode_auto else "BẰNG TAY")
    total = sum(counts.values())
    ok_count = total - counts["Hàng lỗi"]
    ok_rate = (ok_count / total * 100) if total > 0 else 100.0
    s4.metric("Tỷ lệ sản phẩm đạt chuẩn", f"{ok_rate:.1f}%", f"Tổng: {total} sản phẩm")

    if not plc_ok and err_msg:
        st.warning(f"Lưu ý kết nối PLC: {err_msg}")

    # Hàng 5 thẻ đếm sản phẩm
    st.subheader("Sản lượng phân loại theo thời gian thực")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Màu Đỏ", counts["Đỏ"])
    c2.metric("Màu Nâu", counts["Nâu"])
    c3.metric("Màu Vàng", counts["Vàng"])
    c4.metric("Màu Xanh lá", counts["Xanh lá"])
    c5.metric("Hàng Lỗi", counts["Hàng lỗi"])

    st.divider()

    # Hàng hiển thị Camera + Biểu đồ
    col_cam, col_chart = st.columns([1.2, 1])

    with col_cam:
        st.subheader("Camera giám sát trực tiếp")
        cam_slot = st.empty()
        if frame is not None:
            cam_slot.image(frame, channels="RGB", output_format="JPEG")
            if show_mask and mask_valid is not None and mask_any is not None:
                m1, m2 = st.columns(2)
                m1.image(mask_valid, caption=f"Mặt nạ 4 màu chuẩn ({area_valid} px)")
                m2.image(mask_any, caption=f"Mặt nạ quét lỗi ({area_any} px)")
        else:
            cam_slot.info("Đang chờ tín hiệu từ Camera...")

    with col_chart:
        st.subheader("Biểu đồ phân bố sản lượng")
        df_chart = pd.DataFrame({
            "Loại sản phẩm": list(counts.keys()),
            "Số lượng": list(counts.values()),
        }).set_index("Loại sản phẩm")
        st.bar_chart(df_chart, height=260)

        st.subheader("Nhật ký nhận diện gần nhất")
        if logs:
            df_logs = pd.DataFrame(logs)
            st.dataframe(df_logs, height=220, hide_index=True)
            csv_bytes = df_logs.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Tải báo cáo lịch sử (.CSV)",
                data=csv_bytes,
                file_name="bao_cao_phan_loai.csv",
                mime="text/csv",
            )
        else:
            st.caption("Chưa có sản phẩm nào đi qua vùng quét.")


render_live_dashboard()
# dùng lệnh streamlit run dashboard.py để chạy code
#cd "D:\Đồ án tốt nghiệp\Code python"