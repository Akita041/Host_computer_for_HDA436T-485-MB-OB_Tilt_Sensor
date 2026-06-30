import csv
import os
import sys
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

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(APP_DIR, "data")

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
        self.fig = plt.figure(figsize=(4, 3))
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_xlim(-2, 2)
        self.ax.set_ylim(-2, 2)
        self.ax.set_zlim(-2, 2)
        self.ax.set_xlabel("X 前进")
        self.ax.set_ylabel("Y 横向")
        self.ax.set_zlabel("Z 向下")
        self.box_verts = np.array([
            [-1, -0.5, -0.3], [1, -0.5, -0.3], [1, 0.5, -0.3], [-1, 0.5, -0.3],
            [-1, -0.5, 0.3], [1, -0.5, 0.3], [1, 0.5, 0.3], [-1, 0.5, 0.3]
        ])
        self.draw_box(0, 0, 0)

    def draw_box(self, roll, pitch, yaw):
        self.ax.clear()
        self.ax.set_xlim(-2, 2)
        self.ax.set_ylim(-2, 2)
        self.ax.set_zlim(-2, 2)
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_zlabel("Z")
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
            self.ax.plot3D(pts[:,0], pts[:,1], pts[:,2], "gray")
        self.ax.quiver(0,0,0,1.5,0,0, color="r", linewidth=2)
        self.ax.quiver(0,0,0,0,1.5,0, color="g", linewidth=2)
        self.ax.quiver(0,0,0,0,0,1.5, color="b", linewidth=2)
        self.canvas.draw()

# ---------------------- PyQt上位机主窗口 ----------------------
class SensorMainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        # 窗口图标
        icon_path = os.path.join(APP_DIR, "icon", "icon.png")
        if os.path.exists(icon_path):
            self.setWindowIcon(QtGui.QIcon(icon_path))
        self.setWindowTitle("HDA436T-485-MB-OB")
        self.resize(1300, 820)

        self.sensor = None
        self.is_running = False
        self.data_cache = {"roll": [], "pitch": [], "yaw": [], "temp": []}
        self.max_point = 800
        self.time_axis = []
        self.time_cnt = 0
        self.save_enable = False

        self.data_root = DATA_ROOT
        self.save_dir = None
        self.auto_csv_path = None

        self.init_ui()
        self.init_plot()
        self.bind_plot_event()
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
        self.btn_snap = QtWidgets.QPushButton("截图曲线")
        self.btn_export_bundle = QtWidgets.QPushButton("导出数据+图像")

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
        main_layout.addLayout(cmd_layout)

        data_layout = QtWidgets.QHBoxLayout()
        self.label_roll = QtWidgets.QLabel("Roll: ---.--- °")
        self.label_pitch = QtWidgets.QLabel("Pitch: ---.--- °")
        self.label_yaw = QtWidgets.QLabel("Yaw: ---.--- °")
        self.label_temp = QtWidgets.QLabel("Temp: --.- ℃")
        for lab in [self.label_roll, self.label_pitch, self.label_yaw, self.label_temp]:
            lab.setStyleSheet("font-size:14px; font-weight:bold; padding:6px")
            data_layout.addWidget(lab)
        main_layout.addLayout(data_layout)

        plot_3d_layout = QtWidgets.QHBoxLayout()
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.setLabel("left", "角度/温度")
        self.plot_widget.setLabel("bottom", "采样点")
        self.mpl_3d = Mpl3DWidget()
        plot_3d_layout.addWidget(self.plot_widget, stretch=3)
        plot_3d_layout.addWidget(self.mpl_3d, stretch=1)
        main_layout.addLayout(plot_3d_layout)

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
            self.plot_widget.autoRange()

    def refresh_com(self):
        self.cb_com.clear()
        ports = serial.tools.list_ports.comports()
        for p in ports:
            self.cb_com.addItem(p.device)

    def init_plot(self):
        self.curve_roll = self.plot_widget.plot(pen=pg.mkPen("#ff3333", width=2), name="Roll横滚")
        self.curve_pitch = self.plot_widget.plot(pen=pg.mkPen("#33ff33", width=2), name="Pitch俯仰")
        self.curve_yaw = self.plot_widget.plot(pen=pg.mkPen("#3333ff", width=2), name="Yaw航向")
        self.curve_temp = self.plot_widget.plot(pen=pg.mkPen("#ffcc00", width=2), name="温度")
        self.plot_widget.addLegend()

    def log_print(self, msg, err=False):
        t = datetime.now().strftime("%H:%M:%S")
        safe_msg = msg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if err:
            self.log_text.append(f'<span style="color:#ff3333">[{t}] {safe_msg}</span>')
        else:
            self.log_text.append(f"[{t}] {safe_msg}")

    def require_sensor(self):
        if not self.is_running or self.sensor is None:
            self.log_print("请先打开串口", err=True)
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
                        wr.writerow(["time_ms", "roll(°)", "pitch(°)", "yaw(°)", "temp(℃)"])
                self.log_print(f"开启自动CSV存储，文件：{self.auto_csv_path}")
            except Exception as e:
                self.log_print(f"创建CSV失败：{str(e)}", err=True)
        else:
            self.log_print("关闭自动存储")

    def toggle_serial(self):
        if not self.is_running:
            port = self.cb_com.currentText()
            try:
                baud = int(self.baud_edit.text())
                addr = int(self.addr_edit.text())
            except ValueError:
                self.log_print("波特率和地址必须是数字", err=True)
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
            return

        if att is None:
            self.log_print("读取数据失败(CRC/长度异常)", err=True)
            return
        roll = att["roll"]
        pitch = att["pitch"]
        yaw = att["yaw"]
        temp = att["temp"]

        self.label_roll.setText(f"Roll: {roll:.3f} °")
        self.label_pitch.setText(f"Pitch: {pitch:.3f} °")
        self.label_yaw.setText(f"Yaw: {yaw:.3f} °")
        self.label_temp.setText(f"Temp: {temp:.1f} ℃")
        self.mpl_3d.draw_box(roll, pitch, yaw)

        self.time_cnt += 1
        self.time_axis.append(self.time_cnt)
        self.data_cache["roll"].append(roll)
        self.data_cache["pitch"].append(pitch)
        self.data_cache["yaw"].append(yaw)
        self.data_cache["temp"].append(temp)
        if len(self.time_axis) > self.max_point:
            self.time_axis.pop(0)
            self.data_cache["roll"].pop(0)
            self.data_cache["pitch"].pop(0)
            self.data_cache["yaw"].pop(0)
            self.data_cache["temp"].pop(0)
        self.curve_roll.setData(self.time_axis, self.data_cache["roll"])
        self.curve_pitch.setData(self.time_axis, self.data_cache["pitch"])
        self.curve_yaw.setData(self.time_axis, self.data_cache["yaw"])
        self.curve_temp.setData(self.time_axis, self.data_cache["temp"])
        if self.check_auto_range.isChecked():
            self.plot_widget.autoRange()

        if self.save_enable:
            ts = int(time.time()*1000)
            try:
                with open(self.auto_csv_path, "a", encoding="utf-8-sig", newline="") as f:
                    csv.writer(f).writerow([ts, roll, pitch, yaw, temp])
            except Exception as e:
                self.log_print(f"自动写入CSV失败：{str(e)}", err=True)

    def do_zero(self, relative):
        if not self.require_sensor():
            return
        try:
            self.sensor.set_zero(relative)
            txt = "相对置零" if relative else "绝对置零"
            self.log_print(f"下发{txt}指令完成")
        except Exception as e:
            self.log_print(f"置零失败:{e}", err=True)

    def clear_yaw(self):
        if not self.require_sensor():
            return
        try:
            self.sensor.clear_yaw()
            self.log_print("航向角清零完成")
        except Exception as e:
            self.log_print(f"航向清零失败:{e}", err=True)

    def read_sensor_addr(self):
        if not self.require_sensor():
            return
        try:
            addr = self.sensor.read_address()
            self.addr_edit.setText(str(addr))
            self.new_addr_edit.setText(str(addr))
            self.log_print(f"当前传感器地址：{addr}")
        except Exception as e:
            self.log_print(f"读取地址失败:{e}", err=True)

    def set_sensor_addr(self):
        if not self.require_sensor():
            return
        try:
            new_addr = int(self.new_addr_edit.text())
            self.sensor.set_address(new_addr)
            self.addr_edit.setText(str(new_addr))
            self.log_print(f"传感器地址已设置为 {new_addr}")
        except Exception as e:
            self.log_print(f"设置地址失败:{e}", err=True)

    def set_sensor_baud(self):
        if not self.require_sensor():
            return
        try:
            baudrate = int(self.baud_edit.text())
            self.sensor.set_baudrate(baudrate)
            self.log_print(f"传感器波特率已设置为 {baudrate}，重新上电或重连后按新波特率通信")
        except Exception as e:
            self.log_print(f"设置波特率失败:{e}", err=True)

    def set_sensor_parity(self):
        if not self.require_sensor():
            return
        try:
            format_code, _ = PARITY_OPTIONS[self.cb_parity.currentText()]
            self.sensor.set_parity_format(format_code)
            self.log_print(f"通讯字符格式已设置为 {self.cb_parity.currentText()}，重新上电后生效")
        except Exception as e:
            self.log_print(f"设置校验格式失败:{e}", err=True)

    def set_sensor_freq(self):
        if not self.require_sensor():
            return
        try:
            freq_code = FREQ_OPTIONS[self.cb_freq.currentText()]
            self.sensor.set_freq(freq_code)
            self.log_print(f"输出频率已设置为 {self.cb_freq.currentText()}")
        except Exception as e:
            self.log_print(f"设置输出频率失败:{e}", err=True)

    def write_cache_csv(self, path):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["sample_idx", "roll(°)", "pitch(°)", "yaw(°)", "temp(℃)"])
            for i in range(len(self.time_axis)):
                wr.writerow([
                    self.time_axis[i],
                    self.data_cache["roll"][i],
                    self.data_cache["pitch"][i],
                    self.data_cache["yaw"][i],
                    self.data_cache["temp"][i]
                ])

    def export_csv(self):
        if len(self.time_axis) == 0:
            self.log_print("无数据可导出", err=True)
            return
        save_dir = self.make_save_dir("手动导出")
        default_name = os.path.join(save_dir, "sensor_export.csv")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "保存导出数据", default_name, "CSV表格文件(*.csv)"
        )
        if not path:
            return
        try:
            self.write_cache_csv(path)
            self.log_print(f"手动导出成功：{path}")
        except Exception as e:
            self.log_print(f"导出CSV失败:{str(e)}", err=True)

    def save_plot_img(self):
        save_dir = self.make_save_dir("截图曲线")
        default_img = os.path.join(save_dir, "姿态曲线.png")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "保存曲线截图", default_img, "PNG图片(*.png)"
        )
        if not path:
            return
        pix = self.plot_widget.grab()
        pix.save(path)
        self.log_print(f"曲线截图保存成功：{path}")

    def export_data_and_image(self):
        if len(self.time_axis) == 0:
            self.log_print("无数据可导出", err=True)
            return
        save_dir = self.make_save_dir("数据图像导出")
        csv_path = os.path.join(save_dir, "sensor_export.csv")
        img_path = os.path.join(save_dir, "姿态曲线.png")
        try:
            self.write_cache_csv(csv_path)
            pix = self.plot_widget.grab()
            if not pix.save(img_path):
                raise RuntimeError("曲线截图保存失败")
            self.log_print(f"数据和图像导出成功：{save_dir}")
        except Exception as e:
            self.log_print(f"导出数据和图像失败:{str(e)}", err=True)

    def closeEvent(self, event):
        if self.sensor:
            self.sensor.close()
            self.sensor = None
        plt.close("all")
        event.accept()

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    win = SensorMainWindow()
    win.show()
    sys.exit(app.exec_())
