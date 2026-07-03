import csv
import os
import sys
import tempfile
import time
from datetime import datetime

import crcmod.predefined
import matplotlib.pyplot as plt
import numpy as np
import pyqtgraph as pg
import serial
import serial.tools.list_ports
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(os.path.dirname(PACKAGE_DIR))
QtSignal = getattr(QtCore, "pyqtSignal", None) or getattr(QtCore, "Signal")
QtSlot = getattr(QtCore, "pyqtSlot", None) or getattr(QtCore, "Slot")


def resource_path(*parts):
    if getattr(sys, "frozen", False):
        base_dir = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    else:
        base_dir = APP_DIR
    return os.path.join(base_dir, *parts)


def runtime_path(*parts):
    if getattr(sys, "frozen", False):
        base_dir = os.path.dirname(sys.executable)
    else:
        base_dir = APP_DIR
    return os.path.join(base_dir, *parts)


DATA_ROOT = runtime_path("data")

BAUDRATE_CODES = {
    4800: 0xA0,
    9600: 0xA1,
    19200: 0xA2,
    38400: 0xA3,
    115200: 0xA4,
}

PARITY_OPTIONS = {
    "无校验(8N1)": (0x0000, serial.PARITY_NONE),
    "奇校验(8O1)": (0x0001, serial.PARITY_ODD),
    "偶校验(8E1)": (0x0002, serial.PARITY_EVEN),
}

FREQ_OPTIONS = {
    "0:查询": 0x00,
    "1:5Hz": 0x01,
    "2:10Hz": 0x02,
    "3:20Hz": 0x03,
    "4:25Hz": 0x04,
    "5:50Hz": 0x05,
    "6:100Hz": 0x06,
}

CSV_HEADERS = ["time", "sample_idx", "roll(°)", "pitch(°)", "yaw(°)", "temp(℃)", "ground_tilt(°)"]


def make_empty_cache():
    return {"time": [], "roll": [], "pitch": [], "yaw": [], "temp": [], "ground_tilt": []}


def write_csv_data(path, time_axis, data_cache):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(CSV_HEADERS)
        for i in range(len(time_axis)):
            wr.writerow([
                data_cache["time"][i],
                time_axis[i],
                data_cache["roll"][i],
                data_cache["pitch"][i],
                data_cache["yaw"][i],
                data_cache["temp"][i],
                data_cache["ground_tilt"][i]
            ])

# ---------------------- Modbus驱动类 ----------------------
class HDA436T_Modbus:
    def __init__(self, port, baudrate=9600, slave_addr=1, parity=serial.PARITY_EVEN):
        self.ser = serial.Serial(
            port=port,
            baudrate=baudrate,
            bytesize=8,
            parity=parity,
            stopbits=1,
            timeout=0.1
        )
        self.slave_addr = slave_addr

    def calc_modbus_crc(self, data: bytes) -> bytes:
        crc16 = crcmod.predefined.Crc('modbus')
        crc16.update(data)
        crc_val = crc16.crcValue
        return bytes([crc_val & 0xFF, (crc_val >> 8) & 0xFF])

    def _send_request(self, payload: bytes, read_size: int = 256) -> bytes:
        self.ser.reset_input_buffer()
        self.ser.write(payload)
        self.ser.flush()
        time.sleep(0.005)
        resp = self.ser.read(read_size)
        if len(resp) < 5:
            raise RuntimeError("设备无响应或响应长度不足")
        if self.calc_modbus_crc(resp[:-2]) != resp[-2:]:
            raise RuntimeError("响应CRC校验失败")
        return resp

    def _write_single_register(self, register: int, value: int, repeat: int = 2):
        if not 0 <= register <= 0xFFFF:
            raise ValueError("寄存器地址超出范围")
        if not 0 <= value <= 0xFFFF:
            raise ValueError("寄存器值超出范围")
        cmd = bytes([
            self.slave_addr, 0x06,
            (register >> 8) & 0xFF, register & 0xFF,
            (value >> 8) & 0xFF, value & 0xFF
        ])
        cmd += self.calc_modbus_crc(cmd)
        last_resp = None
        for _ in range(repeat):
            last_resp = self._send_request(cmd, read_size=8)
            if last_resp[:6] != cmd[:6]:
                raise RuntimeError("写寄存器响应与请求不一致")
            time.sleep(0.005)
        return last_resp

    def read_attitude(self):
        cmd = bytes([self.slave_addr, 0x03, 0x00, 0x02, 0x00, 0x07])
        cmd += self.calc_modbus_crc(cmd)
        self.ser.reset_input_buffer()
        self.ser.write(cmd)
        self.ser.flush()
        resp = self.ser.read(19)
        if len(resp) < 19 or resp[1] != 0x03 or resp[2] != 0x0E:
            return None
        crc_calc = self.calc_modbus_crc(resp[:-2])
        if crc_calc != resp[-2:]:
            return None
        data = resp[3:-2]
        roll_raw = int.from_bytes(data[0:4], byteorder="little")
        pitch_raw = int.from_bytes(data[4:8], byteorder="little")
        yaw_raw = int.from_bytes(data[8:12], byteorder="little")
        temp_byte = data[12:14]
        roll = (roll_raw - 180000) * 0.001
        pitch = (pitch_raw - 90000) * 0.001
        yaw = (yaw_raw - 180000) * 0.001
        t_sign = (temp_byte[0] >> 4) & 0x01
        t_ten = temp_byte[0] & 0x0F
        t_one = (temp_byte[1] >> 4) & 0x0F
        t_dec = temp_byte[1] & 0x0F
        temp = -(t_ten * 10 + t_one + t_dec / 10) if t_sign else (t_ten * 10 + t_one + t_dec / 10)
        return {"roll": roll, "pitch": pitch, "yaw": yaw, "temp": temp}

    def set_zero(self, relative: bool = True):
        val = 0x00FF if relative else 0x0000
        self._write_single_register(0x0010, val, repeat=2)

    def set_address(self, new_addr: int):
        if not 1 <= new_addr <= 247:
            raise ValueError("Modbus地址范围应为1-247")
        self._write_single_register(0x0011, new_addr, repeat=2)
        self.slave_addr = new_addr

    def set_baudrate(self, baudrate: int):
        if baudrate not in BAUDRATE_CODES:
            raise ValueError("不支持的波特率")
        self._write_single_register(0x0012, BAUDRATE_CODES[baudrate], repeat=2)

    def set_parity_format(self, format_code: int):
        if format_code not in (0x0000, 0x0001, 0x0002):
            raise ValueError("不支持的通讯字符格式")
        self._write_single_register(0x0009, format_code, repeat=2)

    def read_address(self):
        cmd = bytes([0x00, 0x42, 0x00, 0x11, 0x00, 0x01])
        cmd += self.calc_modbus_crc(cmd)
        resp = self._send_request(cmd, read_size=16)
        if len(resp) < 7 or resp[1] != 0x42:
            raise RuntimeError("读取地址响应格式异常")
        byte_count = resp[2]
        data = resp[3:3 + byte_count]
        if not data:
            raise RuntimeError("读取地址响应无数据")
        return data[-1]

    def clear_yaw(self):
        self._write_single_register(0x0015, 0x00FF, repeat=1)

    def set_freq(self, freq_code):
        if freq_code not in FREQ_OPTIONS.values():
            raise ValueError("不支持的输出频率")
        self._write_single_register(0x0013, freq_code, repeat=2)

    def close(self):
        if self.ser.is_open:
            self.ser.close()

# ---------------------- 3D姿态画布控件 ----------------------
class Mpl3DWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.fig = plt.figure(figsize=(4, 3), facecolor="white")
        self.fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.style_axes()
        self.box_verts = np.array([
            [-1, -0.5, -0.3], [1, -0.5, -0.3], [1, 0.5, -0.3], [-1, 0.5, -0.3],
            [-1, -0.5, 0.3], [1, -0.5, 0.3], [1, 0.5, 0.3], [-1, 0.5, 0.3]
        ])
        self.draw_box(0, 0, 0)

    def style_axes(self):
        self.ax.set_xlim(-2, 2)
        self.ax.set_ylim(-2, 2)
        self.ax.set_zlim(-2, 2)
        self.ax.set_xlabel("")
        self.ax.set_ylabel("")
        self.ax.set_zlabel("")
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_zticks([])
        self.ax.grid(False)
        self.ax.view_init(elev=22, azim=-55)
        try:
            self.ax.set_box_aspect((1, 1, 1))
            for axis in (self.ax.xaxis, self.ax.yaxis, self.ax.zaxis):
                axis.pane.set_facecolor((0.98, 0.98, 0.98, 0.25))
                axis.pane.set_edgecolor("#eeeeee")
        except AttributeError:
            pass

    def draw_box(self, roll, pitch, yaw):
        self.ax.clear()
        self.style_axes()
        r = np.radians(roll)
        p = np.radians(pitch)
        y = np.radians(yaw)
        Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
        Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
        R = Rz @ Ry @ Rx
        verts_rot = (R @ self.box_verts.T).T
        edges = [
            [0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],
            [0,4],[1,5],[2,6],[3,7]
        ]
        for e in edges:
            pts = verts_rot[e]
            self.ax.plot3D(pts[:,0], pts[:,1], pts[:,2], color="#666666", linewidth=1.4)
        self.ax.quiver(0,0,0,1.5,0,0, color="#e53935", linewidth=2.2, arrow_length_ratio=0.12)
        self.ax.quiver(0,0,0,0,1.5,0, color="#43a047", linewidth=2.2, arrow_length_ratio=0.12)
        self.ax.quiver(0,0,0,0,0,1.5, color="#1e88e5", linewidth=2.2, arrow_length_ratio=0.12)
        self.canvas.draw()


class GroundSlopeWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.roll = 0.0
        self.pitch = 0.0
        self.total_tilt = 0.0
        self.slope_dir = 0.0
        self.setMinimumHeight(170)

    def update_attitude(self, roll, pitch):
        self.roll = roll
        self.pitch = pitch
        roll_rad = np.radians(roll)
        pitch_rad = np.radians(pitch)
        tan_roll = np.tan(roll_rad)
        tan_pitch = np.tan(pitch_rad)
        self.total_tilt = np.degrees(np.arctan(np.hypot(tan_roll, tan_pitch)))
        self.slope_dir = np.degrees(np.arctan2(tan_roll, tan_pitch))
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        rect = self.rect().adjusted(10, 10, -10, -10)
        painter.fillRect(self.rect(), QtGui.QColor("#ffffff"))

        painter.setPen(QtGui.QPen(QtGui.QColor("#222222")))
        info_font = painter.font()
        info_font.setPointSize(12)
        info_font.setBold(True)
        painter.setFont(info_font)
        info_rect = QtCore.QRect(rect.left(), rect.top(), rect.width(), 28)
        painter.drawText(
            info_rect,
            QtCore.Qt.AlignCenter,
            f"倾斜 {self.total_tilt:.2f}°"
        )

        plot_rect = rect.adjusted(4, 40, -4, -12)
        center_y = plot_rect.center().y()
        center_x = plot_rect.center().x()

        painter.setPen(QtGui.QPen(QtGui.QColor("#d9d9d9"), 1, QtCore.Qt.DashLine))
        painter.drawLine(plot_rect.left(), center_y, plot_rect.right(), center_y)

        base_font = painter.font()
        base_font.setPointSize(8)
        base_font.setBold(False)
        painter.setFont(base_font)
        painter.setPen(QtGui.QPen(QtGui.QColor("#777777")))
        painter.drawText(
            QtCore.QRect(plot_rect.left(), center_y - 22, plot_rect.width(), 18),
            QtCore.Qt.AlignCenter,
            "水平基准"
        )

        painter.setPen(QtGui.QPen(QtGui.QColor("#eeeeee")))
        painter.drawRect(plot_rect)

        max_visual_deg = 30.0
        visual_angle = max(-max_visual_deg, min(max_visual_deg, self.total_tilt))
        if abs(self.total_tilt) > 1e-6:
            sign = 1.0 if (self.pitch + self.roll) >= 0 else -1.0
            visual_angle *= sign

        line_len = plot_rect.width() * 0.78
        angle_rad = np.radians(visual_angle)
        dx = np.cos(angle_rad) * line_len / 2
        dy = np.sin(angle_rad) * line_len / 2
        p1 = QtCore.QPointF(center_x - dx, center_y + dy)
        p2 = QtCore.QPointF(center_x + dx, center_y - dy)

        painter.setPen(QtGui.QPen(QtGui.QColor("#1f77b4"), 5, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(p1, p2)

        painter.setBrush(QtGui.QColor("#1f77b4"))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawEllipse(p1, 4, 4)
        painter.drawEllipse(p2, 4, 4)


def calc_signed_ground_tilt(roll, pitch):
    roll_rad = np.radians(roll)
    pitch_rad = np.radians(pitch)
    tan_roll = np.tan(roll_rad)
    tan_pitch = np.tan(pitch_rad)
    total_tilt = np.degrees(np.arctan(np.hypot(tan_roll, tan_pitch)))
    if total_tilt <= 1e-6:
        return 0.0
    sign_source = pitch if abs(pitch) >= abs(roll) else roll
    return total_tilt if sign_source >= 0 else -total_tilt


class CsvExportWorker(QtCore.QObject):
    finished = QtSignal(str, int)
    failed = QtSignal(str)

    def __init__(self, path, source_path, byte_count, row_count):
        super().__init__()
        self.path = path
        self.source_path = source_path
        self.byte_count = byte_count
        self.row_count = row_count

    @QtSlot()
    def run(self):
        try:
            remaining = self.byte_count
            with open(self.source_path, "rb") as src, open(self.path, "wb") as dst:
                while remaining > 0:
                    chunk = src.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    dst.write(chunk)
                    remaining -= len(chunk)
            self.finished.emit(self.path, self.row_count)
        except Exception as e:
            self.failed.emit(str(e))


# ---------------------- PyQt上位机主窗口 ----------------------
class SensorMainWindow(QtWidgets.QMainWindow):
    csv_export_finished = QtSignal(object, str, int)
    csv_export_failed = QtSignal(object, str)

    def __init__(self):
        super().__init__()
        # 窗口图标
        icon_path = resource_path("icon", "icon.png")
        if os.path.exists(icon_path):
            self.setWindowIcon(QtGui.QIcon(icon_path))
        self.setWindowTitle("HDA436T-485-MB-OB")
        self.resize(1300, 820)

        self.sensor = None
        self.is_running = False
        self.data_cache = make_empty_cache()
        self.time_axis = []
        self.time_cnt = 0
        self.save_enable = False
        self.csv_export_threads = []
        self.csv_export_jobs = []
        self.temp_csv_path = None
        self.temp_csv_file = None
        self.temp_csv_writer = None
        self.temp_csv_rows = 0

        self.data_root = DATA_ROOT
        self.save_dir = None
        self.auto_csv_path = None
        self.init_temp_csv()

        self.init_ui()
        self.init_plot()
        self.bind_plot_event()
        self.csv_export_finished.connect(self.on_csv_export_finished)
        self.csv_export_failed.connect(self.on_csv_export_failed)
        self.timer = QtCore.QTimer()
        self.timer.setInterval(50)
        self.timer.timeout.connect(self.update_data)
        self.log_print(f"数据根目录：{self.data_root}")

    def init_ui(self):
        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QVBoxLayout(central_widget)

        ctrl_layout = QtWidgets.QHBoxLayout()
        self.cb_com = QtWidgets.QComboBox()
        self.btn_refresh_com = QtWidgets.QPushButton("刷新串口")
        self.baud_edit = QtWidgets.QLineEdit("9600")
        self.addr_edit = QtWidgets.QLineEdit("1")
        self.new_addr_edit = QtWidgets.QLineEdit("1")
        self.cb_freq = QtWidgets.QComboBox()
        self.cb_freq.addItems(list(FREQ_OPTIONS.keys()))
        self.cb_parity = QtWidgets.QComboBox()
        self.cb_parity.addItems(list(PARITY_OPTIONS.keys()))
        self.cb_parity.setCurrentText("偶校验(8E1)")
        self.btn_open = QtWidgets.QPushButton("打开串口")
        self.btn_zero_rel = QtWidgets.QPushButton("相对置零")
        self.btn_zero_abs = QtWidgets.QPushButton("绝对置零")
        self.btn_clear_yaw = QtWidgets.QPushButton("航向清零")
        self.btn_read_addr = QtWidgets.QPushButton("读取地址")
        self.btn_set_addr = QtWidgets.QPushButton("设置地址")
        self.btn_set_baud = QtWidgets.QPushButton("设置波特率")
        self.btn_set_parity = QtWidgets.QPushButton("设置校验")
        self.btn_set_freq = QtWidgets.QPushButton("设置频率")
        self.check_auto_save = QtWidgets.QCheckBox("自动存CSV")
        self.check_auto_range = QtWidgets.QCheckBox("曲线自动跟随")
        self.check_auto_range.setChecked(True)
        self.btn_export = QtWidgets.QPushButton("手动导出CSV")
        self.btn_snap = QtWidgets.QPushButton("截图图像")
        self.btn_export_bundle = QtWidgets.QPushButton("导出数据+图像")
        self.btn_clear_state = QtWidgets.QPushButton("清空状态")

        ctrl_layout.addWidget(QtWidgets.QLabel("COM:"))
        ctrl_layout.addWidget(self.cb_com)
        ctrl_layout.addWidget(self.btn_refresh_com)
        ctrl_layout.addWidget(QtWidgets.QLabel("波特率:"))
        ctrl_layout.addWidget(self.baud_edit)
        ctrl_layout.addWidget(QtWidgets.QLabel("地址:"))
        ctrl_layout.addWidget(self.addr_edit)
        ctrl_layout.addWidget(QtWidgets.QLabel("校验:"))
        ctrl_layout.addWidget(self.cb_parity)
        ctrl_layout.addWidget(QtWidgets.QLabel("输出频率:"))
        ctrl_layout.addWidget(self.cb_freq)
        ctrl_layout.addWidget(self.btn_open)
        main_layout.addLayout(ctrl_layout)

        cmd_layout = QtWidgets.QHBoxLayout()
        cmd_layout.addWidget(self.btn_zero_rel)
        cmd_layout.addWidget(self.btn_zero_abs)
        cmd_layout.addWidget(self.btn_clear_yaw)
        cmd_layout.addWidget(self.btn_read_addr)
        cmd_layout.addWidget(QtWidgets.QLabel("新地址:"))
        cmd_layout.addWidget(self.new_addr_edit)
        cmd_layout.addWidget(self.btn_set_addr)
        cmd_layout.addWidget(self.btn_set_baud)
        cmd_layout.addWidget(self.btn_set_parity)
        cmd_layout.addWidget(self.btn_set_freq)
        cmd_layout.addWidget(self.check_auto_save)
        cmd_layout.addWidget(self.check_auto_range)
        cmd_layout.addWidget(self.btn_export)
        cmd_layout.addWidget(self.btn_snap)
        cmd_layout.addWidget(self.btn_export_bundle)
        cmd_layout.addWidget(self.btn_clear_state)
        main_layout.addLayout(cmd_layout)

        data_layout = QtWidgets.QHBoxLayout()
        self.label_roll = QtWidgets.QLabel("Roll: ---.--- °")
        self.label_pitch = QtWidgets.QLabel("Pitch: ---.--- °")
        self.label_yaw = QtWidgets.QLabel("Yaw: ---.--- °")
        self.label_temp = QtWidgets.QLabel("Temp: --.- ℃")
        self.label_time = QtWidgets.QLabel("Time: ---------- --:--:--")
        for lab in [self.label_roll, self.label_pitch, self.label_yaw, self.label_temp, self.label_time]:
            lab.setStyleSheet("font-size:14px; font-weight:bold; padding:6px")
            data_layout.addWidget(lab)
        main_layout.addLayout(data_layout)

        self.visual_widget = QtWidgets.QWidget()
        visual_layout = QtWidgets.QHBoxLayout(self.visual_widget)
        visual_layout.setContentsMargins(0, 0, 0, 0)
        visual_layout.setSpacing(12)

        self.plot_group = QtWidgets.QGroupBox("实时曲线")
        panel_style = (
            "QGroupBox{font-weight:bold; color:#333; border:1px solid #d8d8d8; "
            "border-radius:6px; margin-top:8px; background:#ffffff;} "
            "QGroupBox::title{subcontrol-origin:margin; left:10px; padding:0 4px;}"
        )
        self.plot_group.setStyleSheet(panel_style)
        plot_group_layout = QtWidgets.QVBoxLayout(self.plot_group)
        plot_group_layout.setContentsMargins(8, 8, 8, 8)
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.setLabel("left", "角度/温度")
        self.plot_widget.setLabel("bottom", "采样点")
        plot_group_layout.addWidget(self.plot_widget)

        right_visual_layout = QtWidgets.QVBoxLayout()
        right_visual_layout.setSpacing(12)
        self.ground_group = QtWidgets.QGroupBox("地面平整度")
        self.ground_group.setStyleSheet(panel_style)
        ground_group_layout = QtWidgets.QHBoxLayout(self.ground_group)
        ground_group_layout.setContentsMargins(8, 8, 8, 8)
        ground_group_layout.setSpacing(10)
        self.ground_profile_widget = pg.PlotWidget()
        self.ground_profile_widget.showGrid(x=True, y=True, alpha=0.3)
        self.ground_profile_widget.setLabel("left", "倾角(°)")
        self.ground_profile_widget.setLabel("bottom", "采样点")
        self.ground_profile_widget.setYRange(-30, 30)
        self.ground_profile_widget.addLine(y=0, pen=pg.mkPen("#999999", width=1, style=QtCore.Qt.DashLine))
        ground_group_layout.addWidget(self.ground_profile_widget)

        self.pose_panel = QtWidgets.QWidget()
        pose_panel_layout = QtWidgets.QVBoxLayout(self.pose_panel)
        pose_panel_layout.setContentsMargins(0, 0, 0, 0)
        pose_panel_layout.setSpacing(6)
        pose_title = QtWidgets.QLabel("当前传感器姿态参考")
        pose_title.setStyleSheet("color:#333; font-size:12px; font-weight:bold; padding-left:4px;")
        pose_body_layout = QtWidgets.QHBoxLayout()
        pose_body_layout.setContentsMargins(0, 0, 0, 0)
        pose_body_layout.setSpacing(10)
        self.ground_slope = GroundSlopeWidget()
        self.mpl_3d = Mpl3DWidget()
        pose_body_layout.addWidget(self.ground_slope, stretch=1)
        pose_body_layout.addWidget(self.mpl_3d, stretch=1)
        pose_panel_layout.addWidget(pose_title)
        pose_panel_layout.addLayout(pose_body_layout)

        right_visual_layout.addWidget(self.ground_group, stretch=4)
        right_visual_layout.addWidget(self.pose_panel, stretch=3)
        visual_layout.addWidget(self.plot_group, stretch=4)
        visual_layout.addLayout(right_visual_layout, stretch=2)
        main_layout.addWidget(self.visual_widget)

        self.log_text = QtWidgets.QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(160)
        main_layout.addWidget(self.log_text)

        self.btn_refresh_com.clicked.connect(self.refresh_com)
        self.btn_open.clicked.connect(self.toggle_serial)
        self.btn_zero_rel.clicked.connect(lambda: self.do_zero(True))
        self.btn_zero_abs.clicked.connect(lambda: self.do_zero(False))
        self.btn_clear_yaw.clicked.connect(self.clear_yaw)
        self.btn_read_addr.clicked.connect(self.read_sensor_addr)
        self.btn_set_addr.clicked.connect(self.set_sensor_addr)
        self.btn_set_baud.clicked.connect(self.set_sensor_baud)
        self.btn_set_parity.clicked.connect(self.set_sensor_parity)
        self.btn_set_freq.clicked.connect(self.set_sensor_freq)
        self.btn_export.clicked.connect(self.export_csv)
        self.btn_snap.clicked.connect(self.save_plot_img)
        self.btn_export_bundle.clicked.connect(self.export_data_and_image)
        self.btn_clear_state.clicked.connect(self.clear_all_state)
        self.check_auto_save.stateChanged.connect(self.toggle_auto_save)
        self.refresh_com()

    def bind_plot_event(self):
        # 绑定滚轮、拖拽、双击事件
        self.plot_widget.mouseWheelEvent = self.on_plot_wheel
        self.plot_widget.mouseDragEvent = self.on_plot_drag
        self.plot_widget.scene().sigMouseClicked.connect(self.on_plot_click)

    def on_plot_wheel(self, ev):
        # 滚轮缩放，关闭自动跟随
        self.check_auto_range.setChecked(False)
        super(type(self.plot_widget), self.plot_widget).mouseWheelEvent(ev)

    def on_plot_drag(self, ev):
        # 拖拽平移，关闭自动跟随
        self.check_auto_range.setChecked(False)
        super(type(self.plot_widget), self.plot_widget).mouseDragEvent(ev)

    def on_plot_click(self, ev):
        # 双击画布恢复自动适配
        if ev.double():
            self.check_auto_range.setChecked(True)
            self.update_plot_ranges()

    def refresh_com(self):
        self.cb_com.clear()
        ports = serial.tools.list_ports.comports()
        for p in ports:
            self.cb_com.addItem(p.device)

    def init_plot(self):
        self.plot_legend = self.plot_widget.addLegend(offset=(-10, 10))
        self.ground_legend = self.ground_profile_widget.addLegend(offset=(-10, 10))
        self.curve_roll = self.plot_widget.plot(pen=pg.mkPen("#ff3333", width=2), name="红色 Roll横滚")
        self.curve_pitch = self.plot_widget.plot(pen=pg.mkPen("#33aa33", width=2), name="绿色 Pitch俯仰")
        self.curve_yaw = self.plot_widget.plot(pen=pg.mkPen("#3333ff", width=2), name="蓝色 Yaw航向")
        self.curve_temp = self.plot_widget.plot(pen=pg.mkPen("#ffcc00", width=2), name="黄色 Temp温度")
        self.curve_ground_tilt = self.ground_profile_widget.plot(
            pen=pg.mkPen("#1f77b4", width=2),
            name="蓝色 地面倾角"
        )

    def update_ground_profile_range(self):
        if not self.data_cache["ground_tilt"]:
            self.ground_profile_widget.setYRange(-30, 30)
            return
        max_abs = max(abs(v) for v in self.data_cache["ground_tilt"])
        y_limit = max(5.0, min(90.0, max_abs * 1.15))
        self.ground_profile_widget.setYRange(-y_limit, y_limit)

    def update_main_plot_range(self):
        if not self.time_axis:
            self.plot_widget.setXRange(0, 1, padding=0)
            self.plot_widget.setYRange(-1, 1, padding=0)
            return

        visible_values = []
        for key in ("roll", "pitch", "yaw", "temp"):
            visible_values.extend(self.data_cache[key])
        if not visible_values:
            return

        y_min = min(visible_values)
        y_max = max(visible_values)
        if abs(y_max - y_min) < 1e-9:
            pad = max(1.0, abs(y_max) * 0.1)
        else:
            pad = max(1.0, (y_max - y_min) * 0.08)
        self.plot_widget.setXRange(self.time_axis[0], self.time_axis[-1], padding=0.02)
        self.plot_widget.setYRange(y_min - pad, y_max + pad, padding=0)

    def update_plot_ranges(self):
        self.update_main_plot_range()
        if self.time_axis:
            self.ground_profile_widget.setXRange(self.time_axis[0], self.time_axis[-1], padding=0.02)
        else:
            self.ground_profile_widget.setXRange(0, 1, padding=0)
        self.update_ground_profile_range()

    def make_default_save_path(self, action_name, filename):
        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        return os.path.join(self.data_root, f"{timestamp}-{action_name}", filename)

    def ensure_parent_dir(self, path):
        parent_dir = os.path.dirname(os.path.abspath(path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    def log_print(self, msg, err=False):
        t = datetime.now().strftime("%H:%M:%S")
        safe_msg = msg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if err:
            self.log_text.append(f'<span style="color:#ff3333">[{t}] {safe_msg}</span>')
        else:
            self.log_text.append(f"[{t}] {safe_msg}")

    def show_info(self, title, msg):
        QtWidgets.QMessageBox.information(self, title, msg)

    def show_warning(self, title, msg):
        QtWidgets.QMessageBox.warning(self, title, msg)

    def require_sensor(self):
        if not self.is_running or self.sensor is None:
            self.log_print("请先打开串口", err=True)
            self.show_warning("操作提示", "请先打开串口，再执行该操作。")
            return False
        return True

    def make_save_dir(self, action_name="保存"):
        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        folder_name = f"{timestamp}-{action_name}"
        save_dir = os.path.join(self.data_root, folder_name)
        suffix = 1
        while os.path.exists(save_dir):
            save_dir = os.path.join(self.data_root, f"{folder_name}-{suffix}")
            suffix += 1
        os.makedirs(save_dir, exist_ok=True)
        self.save_dir = save_dir
        return save_dir

    def toggle_auto_save(self, state):
        self.save_enable = state == QtCore.Qt.Checked
        if self.save_enable:
            save_dir = self.make_save_dir("自动保存")
            self.auto_csv_path = os.path.join(save_dir, "sensor_auto_log.csv")
            file_exist = os.path.exists(self.auto_csv_path)
            try:
                with open(self.auto_csv_path, "a", encoding="utf-8-sig", newline="") as f:
                    wr = csv.writer(f)
                    if not file_exist:
                        wr.writerow(CSV_HEADERS)
                self.log_print(f"开启自动CSV存储，文件：{self.auto_csv_path}")
            except Exception as e:
                self.log_print(f"创建CSV失败：{str(e)}", err=True)
                self.show_warning("自动保存失败", f"创建自动保存CSV失败：\n{str(e)}")
                self.save_enable = False
                self.check_auto_save.blockSignals(True)
                self.check_auto_save.setChecked(False)
                self.check_auto_save.blockSignals(False)
        else:
            self.log_print("关闭自动存储")

    def toggle_serial(self):
        if not self.is_running:
            port = self.cb_com.currentText()
            if not port:
                self.log_print("未选择串口", err=True)
                self.show_warning("串口提示", "未检测到可用串口，请检查设备连接后点击“刷新串口”。")
                return
            try:
                baud = int(self.baud_edit.text())
                addr = int(self.addr_edit.text())
            except ValueError:
                self.log_print("波特率和地址必须是数字", err=True)
                self.show_warning("参数错误", "波特率和地址必须填写数字。")
                return
            _, parity = PARITY_OPTIONS[self.cb_parity.currentText()]
            freq_code = FREQ_OPTIONS[self.cb_freq.currentText()]
            try:
                self.sensor = HDA436T_Modbus(port=port, baudrate=baud, slave_addr=addr, parity=parity)
                if freq_code != 0:
                    self.sensor.set_freq(freq_code)
                    self.log_print(f"已设置输出频率 {self.cb_freq.currentText()}")
                self.is_running = True
                self.timer.start()
                self.btn_open.setText("关闭串口")
                self.log_print(f"串口 {port} 打开成功")
            except Exception as e:
                self.log_print(f"串口打开失败: {str(e)}", err=True)
                self.show_warning("串口打开失败", f"串口打开失败：\n{str(e)}")
        else:
            self.timer.stop()
            if self.sensor:
                self.sensor.close()
                self.sensor = None
            self.is_running = False
            self.btn_open.setText("打开串口")
            self.log_print("串口已关闭")

    def update_data(self):
        if not self.is_running or self.sensor is None:
            return
        try:
            att = self.sensor.read_attitude()
        except Exception as e:
            self.log_print(f"串口读取异常，断开连接：{str(e)}", err=True)
            self.timer.stop()
            if self.sensor:
                self.sensor.close()
            self.sensor = None
            self.is_running = False
            self.btn_open.setText("打开串口")
            self.show_warning("串口已断开", f"串口读取异常，已自动断开连接：\n{str(e)}")
            return

        if att is None:
            self.log_print("读取数据失败(CRC/长度异常)", err=True)
            return
        roll = att["roll"]
        pitch = att["pitch"]
        yaw = att["yaw"]
        temp = att["temp"]
        ground_tilt = calc_signed_ground_tilt(roll, pitch)
        sample_time = datetime.now()
        sample_time_text = sample_time.strftime("%Y-%m-%d %H:%M:%S")

        self.label_roll.setText(f"Roll: {roll:.3f} °")
        self.label_pitch.setText(f"Pitch: {pitch:.3f} °")
        self.label_yaw.setText(f"Yaw: {yaw:.3f} °")
        self.label_temp.setText(f"Temp: {temp:.1f} ℃")
        self.label_time.setText(f"Time: {sample_time_text}")
        self.mpl_3d.draw_box(roll, pitch, yaw)
        self.ground_slope.update_attitude(roll, pitch)

        self.time_cnt += 1
        self.time_axis.append(self.time_cnt)
        self.data_cache["time"].append(sample_time_text)
        self.data_cache["roll"].append(roll)
        self.data_cache["pitch"].append(pitch)
        self.data_cache["yaw"].append(yaw)
        self.data_cache["temp"].append(temp)
        self.data_cache["ground_tilt"].append(ground_tilt)
        self.append_temp_csv_row([sample_time_text, self.time_cnt, roll, pitch, yaw, temp, ground_tilt])
        self.curve_roll.setData(self.time_axis, self.data_cache["roll"])
        self.curve_pitch.setData(self.time_axis, self.data_cache["pitch"])
        self.curve_yaw.setData(self.time_axis, self.data_cache["yaw"])
        self.curve_temp.setData(self.time_axis, self.data_cache["temp"])
        self.curve_ground_tilt.setData(self.time_axis, self.data_cache["ground_tilt"])
        if self.check_auto_range.isChecked():
            self.update_plot_ranges()

        if self.save_enable:
            try:
                with open(self.auto_csv_path, "a", encoding="utf-8-sig", newline="") as f:
                    csv.writer(f).writerow([sample_time_text, self.time_cnt, roll, pitch, yaw, temp, ground_tilt])
            except Exception as e:
                self.log_print(f"自动写入CSV失败：{str(e)}", err=True)

    def do_zero(self, relative):
        if not self.require_sensor():
            return
        try:
            self.sensor.set_zero(relative)
            txt = "相对置零" if relative else "绝对置零"
            self.log_print(f"下发{txt}指令完成")
            self.show_info("操作成功", f"{txt}完成。")
        except Exception as e:
            self.log_print(f"置零失败:{e}", err=True)
            self.show_warning("操作失败", f"置零失败：\n{e}")

    def clear_yaw(self):
        if not self.require_sensor():
            return
        try:
            self.sensor.clear_yaw()
            self.log_print("航向角清零完成")
            self.show_info("操作成功", "航向角清零完成。")
        except Exception as e:
            self.log_print(f"航向清零失败:{e}", err=True)
            self.show_warning("操作失败", f"航向清零失败：\n{e}")

    def read_sensor_addr(self):
        if not self.require_sensor():
            return
        try:
            addr = self.sensor.read_address()
            self.addr_edit.setText(str(addr))
            self.new_addr_edit.setText(str(addr))
            self.log_print(f"当前传感器地址：{addr}")
            self.show_info("读取成功", f"当前传感器地址：{addr}")
        except Exception as e:
            self.log_print(f"读取地址失败:{e}", err=True)
            self.show_warning("读取失败", f"读取地址失败：\n{e}")

    def set_sensor_addr(self):
        if not self.require_sensor():
            return
        try:
            new_addr = int(self.new_addr_edit.text())
            self.sensor.set_address(new_addr)
            self.addr_edit.setText(str(new_addr))
            self.log_print(f"传感器地址已设置为 {new_addr}")
            self.show_info("设置成功", f"传感器地址已设置为 {new_addr}。")
        except Exception as e:
            self.log_print(f"设置地址失败:{e}", err=True)
            self.show_warning("设置失败", f"设置地址失败：\n{e}")

    def set_sensor_baud(self):
        if not self.require_sensor():
            return
        try:
            baudrate = int(self.baud_edit.text())
            self.sensor.set_baudrate(baudrate)
            self.log_print(f"传感器波特率已设置为 {baudrate}，重新上电或重连后按新波特率通信")
            self.show_info("设置成功", f"传感器波特率已设置为 {baudrate}。\n请重新上电或重连后按新波特率通信。")
        except Exception as e:
            self.log_print(f"设置波特率失败:{e}", err=True)
            self.show_warning("设置失败", f"设置波特率失败：\n{e}")

    def set_sensor_parity(self):
        if not self.require_sensor():
            return
        try:
            format_code, _ = PARITY_OPTIONS[self.cb_parity.currentText()]
            self.sensor.set_parity_format(format_code)
            self.log_print(f"通讯字符格式已设置为 {self.cb_parity.currentText()}，重新上电后生效")
            self.show_info("设置成功", f"通讯字符格式已设置为 {self.cb_parity.currentText()}。\n重新上电后生效。")
        except Exception as e:
            self.log_print(f"设置校验格式失败:{e}", err=True)
            self.show_warning("设置失败", f"设置校验格式失败：\n{e}")

    def set_sensor_freq(self):
        if not self.require_sensor():
            return
        try:
            freq_code = FREQ_OPTIONS[self.cb_freq.currentText()]
            self.sensor.set_freq(freq_code)
            self.log_print(f"输出频率已设置为 {self.cb_freq.currentText()}")
            self.show_info("设置成功", f"输出频率已设置为 {self.cb_freq.currentText()}。")
        except Exception as e:
            self.log_print(f"设置输出频率失败:{e}", err=True)
            self.show_warning("设置失败", f"设置输出频率失败：\n{e}")

    def init_temp_csv(self):
        temp_file = tempfile.NamedTemporaryFile(
            prefix="hda436t_full_",
            suffix=".csv",
            delete=False,
            mode="w",
            encoding="utf-8-sig",
            newline=""
        )
        self.temp_csv_path = temp_file.name
        self.temp_csv_file = temp_file
        self.temp_csv_writer = csv.writer(temp_file)
        self.temp_csv_writer.writerow(CSV_HEADERS)
        self.temp_csv_file.flush()

    def append_temp_csv_row(self, row):
        if self.temp_csv_writer is None:
            self.init_temp_csv()
        self.temp_csv_writer.writerow(row)
        self.temp_csv_rows += 1
        if self.temp_csv_rows % 100 == 0:
            self.temp_csv_file.flush()

    def make_full_csv_snapshot(self):
        if self.temp_csv_file is not None:
            self.temp_csv_file.flush()
        return self.temp_csv_path, os.path.getsize(self.temp_csv_path), self.temp_csv_rows

    def write_cache_csv(self, path):
        source_path, byte_count, _ = self.make_full_csv_snapshot()
        remaining = byte_count
        with open(source_path, "rb") as src, open(path, "wb") as dst:
            while remaining > 0:
                chunk = src.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                dst.write(chunk)
                remaining -= len(chunk)

    def set_save_buttons_enabled(self, enabled):
        for btn in (self.btn_export, self.btn_snap, self.btn_export_bundle, self.btn_clear_state):
            btn.setEnabled(enabled)

    def save_csv_async(self, path, success_title, success_message, error_title):
        if self.csv_export_jobs:
            self.log_print("已有CSV后台保存任务未完成", err=True)
            self.show_warning("正在保存", "CSV后台保存尚未完成，请等待当前保存完成后再操作。")
            return False
        self.ensure_parent_dir(path)
        source_path, byte_count, row_count = self.make_full_csv_snapshot()
        thread = QtCore.QThread(self)
        worker = CsvExportWorker(path, source_path, byte_count, row_count)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        job = {
            "thread": thread,
            "worker": worker,
            "success_title": success_title,
            "success_message": success_message,
            "error_title": error_title,
        }

        worker.finished.connect(
            lambda saved_path, saved_rows: self.csv_export_finished.emit(job, saved_path, saved_rows)
        )
        worker.failed.connect(lambda error_msg: self.csv_export_failed.emit(job, error_msg))
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self.csv_export_threads.append(thread)
        self.csv_export_jobs.append(job)
        self.set_save_buttons_enabled(False)
        thread.start()
        self.log_print(f"开始后台保存CSV：{path}，共 {row_count} 条")
        return True

    @QtSlot(object, str, int)
    def on_csv_export_finished(self, job, saved_path, row_count):
        thread = job.get("thread")
        self.log_print(f"CSV异步保存成功：{saved_path}，共 {row_count} 条")
        if job in self.csv_export_jobs:
            self.csv_export_jobs.remove(job)
        if thread in self.csv_export_threads:
            self.csv_export_threads.remove(thread)
        self.set_save_buttons_enabled(True)
        if thread is not None:
            thread.quit()
        self.show_info(job["success_title"], job["success_message"](saved_path, row_count))

    @QtSlot(object, str)
    def on_csv_export_failed(self, job, error_msg):
        thread = job.get("thread")
        self.log_print(f"CSV异步保存失败:{error_msg}", err=True)
        if job in self.csv_export_jobs:
            self.csv_export_jobs.remove(job)
        if thread in self.csv_export_threads:
            self.csv_export_threads.remove(thread)
        self.set_save_buttons_enabled(True)
        if thread is not None:
            thread.quit()
        self.show_warning(job["error_title"], f"CSV保存失败：\n{error_msg}")

    def reset_temp_csv(self):
        if self.temp_csv_file is not None:
            self.temp_csv_file.close()
            self.temp_csv_file = None
        if self.temp_csv_path and os.path.exists(self.temp_csv_path):
            try:
                os.remove(self.temp_csv_path)
            except OSError:
                pass
        self.temp_csv_path = None
        self.temp_csv_writer = None
        self.temp_csv_rows = 0
        self.init_temp_csv()

    def clear_all_state(self):
        if self.csv_export_jobs:
            self.show_warning("正在保存", "CSV后台保存尚未完成，请等待保存完成后再清空状态。")
            return
        if self.is_running:
            self.timer.stop()
        if self.sensor:
            self.sensor.close()
            self.sensor = None
        self.is_running = False
        self.btn_open.setText("打开串口")
        self.data_cache = make_empty_cache()
        self.time_axis = []
        self.time_cnt = 0
        self.save_enable = False
        self.auto_csv_path = None
        self.save_dir = None
        self.check_auto_save.blockSignals(True)
        self.check_auto_save.setChecked(False)
        self.check_auto_save.blockSignals(False)
        self.check_auto_range.setChecked(True)
        self.reset_temp_csv()
        self.curve_roll.setData([], [])
        self.curve_pitch.setData([], [])
        self.curve_yaw.setData([], [])
        self.curve_temp.setData([], [])
        self.curve_ground_tilt.setData([], [])
        self.update_plot_ranges()
        self.label_roll.setText("Roll: ---.--- °")
        self.label_pitch.setText("Pitch: ---.--- °")
        self.label_yaw.setText("Yaw: ---.--- °")
        self.label_temp.setText("Temp: --.- ℃")
        self.label_time.setText("Time: ---------- --:--:--")
        self.ground_slope.update_attitude(0, 0)
        self.mpl_3d.draw_box(0, 0, 0)
        self.log_text.clear()
        self.log_print(f"数据根目录：{self.data_root}")
        self.log_print("已清空状态")

    def save_display_images(self, save_dir):
        curve_path = os.path.join(save_dir, "姿态曲线.png")
        slope_path = os.path.join(save_dir, "地面平整度.png")
        curve_pix = self.plot_group.grab()
        slope_pix = self.ground_profile_widget.grab()
        if not curve_pix.save(curve_path):
            raise RuntimeError("姿态曲线截图保存失败")
        if not slope_pix.save(slope_path):
            raise RuntimeError("地面平整度截图保存失败")
        return curve_path, slope_path

    def export_csv(self):
        self.log_print("收到手动导出CSV请求")
        if self.temp_csv_rows == 0:
            self.log_print("无数据可导出", err=True)
            self.show_warning("导出提示", "当前还没有采集数据，无法导出CSV。")
            return
        default_name = self.make_default_save_path("手动导出", "sensor_export.csv")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "保存导出数据", default_name, "CSV表格文件(*.csv)"
        )
        if not path:
            self.log_print("已取消手动导出CSV")
            return
        self.save_csv_async(
            path,
            "保存成功",
            lambda saved_path, row_count: f"CSV已后台保存完成：\n{saved_path}\n共 {row_count} 条数据。",
            "保存失败"
        )

    def save_plot_img(self):
        self.log_print("收到截图图像保存请求")
        save_dir = self.make_save_dir("截图图像")
        try:
            curve_path, slope_path = self.save_display_images(save_dir)
            self.log_print(f"图像截图保存成功：{curve_path}，{slope_path}")
            self.show_info(
                "保存成功",
                f"图像已保存：\n{curve_path}\n{slope_path}"
            )
        except Exception as e:
            self.log_print(f"图像截图保存失败:{str(e)}", err=True)
            self.show_warning("保存失败", f"图像截图保存失败：\n{str(e)}")

    def export_data_and_image(self):
        self.log_print("收到导出数据和图像请求")
        if self.temp_csv_rows == 0:
            self.log_print("无数据可导出", err=True)
            self.show_warning("导出提示", "当前还没有采集数据，无法导出数据和图像。")
            return
        save_dir = self.make_save_dir("数据图像导出")
        csv_path = os.path.join(save_dir, "sensor_export.csv")
        try:
            curve_path, slope_path = self.save_display_images(save_dir)
            self.log_print(f"图像保存成功，开始后台导出全量CSV：{save_dir}")
            self.save_csv_async(
                csv_path,
                "保存成功",
                lambda saved_path, row_count: (
                    f"数据和图像已保存：\n{saved_path}\n{curve_path}\n{slope_path}\n"
                    f"CSV共 {row_count} 条数据。"
                ),
                "保存失败"
            )
        except Exception as e:
            self.log_print(f"导出数据和图像失败:{str(e)}", err=True)
            self.show_warning("保存失败", f"导出数据和图像失败：\n{str(e)}")

    def closeEvent(self, event):
        if self.csv_export_jobs:
            self.show_warning("正在保存", "CSV后台保存尚未完成，请等待保存完成后再关闭程序。")
            event.ignore()
            return
        if self.sensor:
            self.sensor.close()
            self.sensor = None
        if self.temp_csv_file is not None:
            self.temp_csv_file.close()
            self.temp_csv_file = None
        if self.temp_csv_path and os.path.exists(self.temp_csv_path):
            try:
                os.remove(self.temp_csv_path)
            except OSError:
                pass
        plt.close("all")
        event.accept()

def main():
    app = QtWidgets.QApplication(sys.argv)
    win = SensorMainWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
