import csv
import sys
from datetime import datetime

import crcmod.predefined
import pyqtgraph as pg
import serial
from pyqtgraph.Qt import QtCore, QtWidgets


class HDA436T_Modbus:
    def __init__(self, port, baudrate=9600, slave_addr=1):
        self.ser = serial.Serial(
            port=port,
            baudrate=baudrate,
            bytesize=8,
            parity=serial.PARITY_EVEN,
            stopbits=1,
            timeout=0.1
        )
        self.slave_addr = slave_addr

    def calc_modbus_crc(self, data: bytes) -> bytes:
        crc16 = crcmod.predefined.Crc('modbus')
        crc16.update(data)
        crc_val = crc16.crcValue
        return bytes([crc_val & 0xFF, (crc_val >> 8) & 0xFF])

    def read_attitude(self):
        cmd = bytes([self.slave_addr, 0x03, 0x00, 0x02, 0x00, 0x07])
        cmd += self.calc_modbus_crc(cmd)
        self.ser.write(cmd)
        resp = self.ser.read(20)
        if len(resp) < 16:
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
        cmd = bytes([self.slave_addr, 0x06, 0x00, 0x10, val & 0xFF, (val >> 8) & 0xFF])
        cmd += self.calc_modbus_crc(cmd)
        for _ in range(2):
            self.ser.write(cmd)
            self.ser.read(10)

    def close(self):
        if self.ser.is_open:
            self.ser.close()

# ---------------------- PyQt上位机界面 ----------------------
class SensorMainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HDA436T 倾角传感器上位机")
        self.resize(1100, 750)
        self.sensor = None
        self.is_running = False
        self.data_cache = {"roll": [], "pitch": [], "yaw": [], "temp": []}
        self.max_point = 800  # 曲线最大点数
        self.time_axis = []
        self.time_cnt = 0

        self.init_ui()
        self.init_plot()
        self.timer = QtCore.QTimer()
        self.timer.setInterval(50)
        self.timer.timeout.connect(self.update_data)

    def init_ui(self):
        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QVBoxLayout(central_widget)

        # 顶部控制栏
        ctrl_layout = QtWidgets.QHBoxLayout()
        self.com_port_edit = QtWidgets.QLineEdit("COM3")
        self.baud_edit = QtWidgets.QLineEdit("9600")
        self.addr_edit = QtWidgets.QLineEdit("1")
        self.btn_open = QtWidgets.QPushButton("打开串口")
        self.btn_zero_rel = QtWidgets.QPushButton("相对置零")
        self.btn_zero_abs = QtWidgets.QPushButton("绝对置零")
        self.btn_save_csv = QtWidgets.QPushButton("导出CSV")

        ctrl_layout.addWidget(QtWidgets.QLabel("串口号:"))
        ctrl_layout.addWidget(self.com_port_edit)
        ctrl_layout.addWidget(QtWidgets.QLabel("波特率:"))
        ctrl_layout.addWidget(self.baud_edit)
        ctrl_layout.addWidget(QtWidgets.QLabel("从站地址:"))
        ctrl_layout.addWidget(self.addr_edit)
        ctrl_layout.addWidget(self.btn_open)
        ctrl_layout.addWidget(self.btn_zero_rel)
        ctrl_layout.addWidget(self.btn_zero_abs)
        ctrl_layout.addWidget(self.btn_save_csv)
        main_layout.addLayout(ctrl_layout)

        # 实时数值显示区
        data_layout = QtWidgets.QHBoxLayout()
        self.label_roll = QtWidgets.QLabel("Roll: ---.--- °")
        self.label_pitch = QtWidgets.QLabel("Pitch: ---.--- °")
        self.label_yaw = QtWidgets.QLabel("Yaw: ---.--- °")
        self.label_temp = QtWidgets.QLabel("Temp: --.- ℃")
        for lab in [self.label_roll, self.label_pitch, self.label_yaw, self.label_temp]:
            lab.setStyleSheet("font-size:14px; font-weight:bold; padding:6px")
            data_layout.addWidget(lab)
        main_layout.addLayout(data_layout)

        # 绘图区域
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.setLabel("left", "数值")
        self.plot_widget.setLabel("bottom", "采样点")
        main_layout.addWidget(self.plot_widget)

        # 报文日志区
        self.log_text = QtWidgets.QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(160)
        main_layout.addWidget(self.log_text)

        # 绑定按钮信号
        self.btn_open.clicked.connect(self.toggle_serial)
        self.btn_zero_rel.clicked.connect(self.do_zero_rel)
        self.btn_zero_abs.clicked.connect(self.do_zero_abs)
        self.btn_save_csv.clicked.connect(self.export_csv)

    def init_plot(self):
        self.curve_roll = self.plot_widget.plot(pen=pg.mkPen("#ff3333", width=2), name="Roll")
        self.curve_pitch = self.plot_widget.plot(pen=pg.mkPen("#33ff33", width=2), name="Pitch")
        self.curve_yaw = self.plot_widget.plot(pen=pg.mkPen("#3333ff", width=2), name="Yaw")
        self.curve_temp = self.plot_widget.plot(pen=pg.mkPen("#ffcc00", width=2), name="Temp")
        self.plot_widget.addLegend()

    def log_print(self, msg):
        t = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{t}] {msg}")

    def toggle_serial(self):
        if not self.is_running:
            port = self.com_port_edit.text().strip()
            baud = int(self.baud_edit.text())
            addr = int(self.addr_edit.text())
            try:
                self.sensor = HDA436T_Modbus(port=port, baudrate=baud, slave_addr=addr)
                self.is_running = True
                self.timer.start()
                self.btn_open.setText("关闭串口")
                self.log_print(f"串口 {port} 打开成功")
            except Exception as e:
                self.log_print(f"串口打开失败: {str(e)}")
        else:
            self.timer.stop()
            if self.sensor:
                self.sensor.close()
                self.sensor = None
            self.is_running = False
            self.btn_open.setText("打开串口")
            self.log_print("串口已关闭")

    def update_data(self):
        att = self.sensor.read_attitude()
        if att is None:
            self.log_print("读取传感器数据失败（长度不足/CRC错误）")
            return

        roll = att["roll"]
        pitch = att["pitch"]
        yaw = att["yaw"]
        temp = att["temp"]

        # 更新文字显示
        self.label_roll.setText(f"Roll: {roll:.3f} °")
        self.label_pitch.setText(f"Pitch: {pitch:.3f} °")
        self.label_yaw.setText(f"Yaw: {yaw:.3f} °")
        self.label_temp.setText(f"Temp: {temp:.1f} ℃")

        # 缓存数据，限制长度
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

        # 更新四条曲线
        self.curve_roll.setData(self.time_axis, self.data_cache["roll"])
        self.curve_pitch.setData(self.time_axis, self.data_cache["pitch"])
        self.curve_yaw.setData(self.time_axis, self.data_cache["yaw"])
        self.curve_temp.setData(self.time_axis, self.data_cache["temp"])

    def do_zero_rel(self):
        if not self.is_running or self.sensor is None:
            self.log_print("请先打开串口！")
            return
        try:
            self.sensor.set_zero(relative=True)
            self.log_print("已下发【相对置零】指令")
        except Exception as e:
            self.log_print(f"置零失败: {e}")

    def do_zero_abs(self):
        if not self.is_running or self.sensor is None:
            self.log_print("请先打开串口！")
            return
        try:
            self.sensor.set_zero(relative=False)
            self.log_print("已下发【绝对置零】指令")
        except Exception as e:
            self.log_print(f"置零失败: {e}")

    def export_csv(self):
        if len(self.time_axis) == 0:
            self.log_print("暂无数据可导出")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存数据", "sensor_data.csv", "CSV File (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8", newline="") as f:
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
            self.log_print(f"数据已导出至: {path}")
        except Exception as e:
            self.log_print(f"导出失败: {e}")

    def closeEvent(self, event):
        if self.sensor:
            self.sensor.close()
        event.accept()

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    win = SensorMainWindow()
    win.show()
    sys.exit(app.exec_())