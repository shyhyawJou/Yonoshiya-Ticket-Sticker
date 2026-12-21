# -- coding: utf-8 --

import sys
import os
import platform
from ctypes import *
import cv2
from loguru import logger
import numpy as np
import traceback
import ctypes
import re
import time
import yaml
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from config import Config
from mmr_engine import Rotated_RTMDET
from config import _load_yaml
from utils.mqtt_bus import MqttBus



# 兼容不同操作系统加载 动态库
currentsystem = platform.system()
if currentsystem == 'Windows':
    sys.path.append(os.path.join(os.getenv('MVCAM_COMMON_RUNENV'), "Samples", "Python", "MvImport"))
else:
    sys.path.append(os.path.join("..", "..", "MvImport"))

try:
    from stream_vision.MvCameraControl_class import *
except Exception as e:
    logger.warning(f'{e}')

# 兼容Python 2.x和3.x的输入处理
if sys.version_info[0] < 3:
    input_func = raw_input
else:
    input_func = input


# ---------------------------------------------------------------------------
# HikDeviceManager：負責「與單一相機無關」的全域層級操作
#   - 字串解碼（decoding_char）
#   - 列舉裝置（enum_devices）
#   - SDK 初始化 / 反初始化（initialize / finalize），方便搭配 with 使用
# ---------------------------------------------------------------------------
class HikDeviceManager:
    """
    負責 SDK 初始化/反初始化、列舉裝置、字串解碼等與單一相機無關的全域操作。

    一般使用者不需要直接操作這個 class —— HikCamera 內部已經自動建立並管理一個
    HikDeviceManager 實例。只有在你想自己客製化裝置列舉流程時才需要直接用它，例如:

        mgr = HikDeviceManager()
        mgr.initialize()
        device_list = mgr.enum_devices()
        mgr.finalize()
    """

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finalize()
        return False

    # ---------------- SDK 初始化 ----------------
    @staticmethod
    def initialize():
        """初始化 SDK，並印出版本號"""
        MvCamera.MV_CC_Initialize()
        sdk_version = MvCamera.MV_CC_GetSDKVersion()
        logger.info("SDKVersion[0x%x]" % sdk_version)
        return sdk_version

    @staticmethod
    def finalize():
        """反初始化 SDK"""
        MvCamera.MV_CC_Finalize()

    # ---------------- 字串解碼 ----------------
    @staticmethod
    def decoding_char(ctypes_char_array):
        """
        安全地从 ctypes 字符数组中解码出字符串。
        适用于 Python 2.x 和 3.x，以及 32/64 位环境。
        """
        byte_str = memoryview(ctypes_char_array).tobytes()

        null_index = byte_str.find(b'\x00')
        if null_index != -1:
            byte_str = byte_str[:null_index]

        for encoding in ['gbk', 'utf-8', 'latin-1']:
            try:
                return byte_str.decode(encoding)
            except UnicodeDecodeError:
                continue

        return byte_str.decode('latin-1', errors='replace')

    # ---------------- 列舉裝置 ----------------
    def enum_devices(self):
        """
        列舉所有可用裝置，回傳 deviceList (MV_CC_DEVICE_INFO_LIST)
        """
        deviceList = MV_CC_DEVICE_INFO_LIST()
        tlayerType = (MV_GIGE_DEVICE | MV_USB_DEVICE | MV_GENTL_CAMERALINK_DEVICE
                      | MV_GENTL_CXP_DEVICE | MV_GENTL_XOF_DEVICE)

        ret = MvCamera.MV_CC_EnumDevices(tlayerType, deviceList)
        if ret != 0:
            raise RuntimeError("enum devices fail! ret[0x%x]" % ret)

        if deviceList.nDeviceNum == 0:
            raise RuntimeError("find no device!")

        logger.info("Find %d devices!" % deviceList.nDeviceNum)

        for i in range(0, deviceList.nDeviceNum):
            self._print_device_info(deviceList, i)

        return deviceList

    def _print_device_info(self, deviceList, index):
        """印出單一裝置的型號、序號/IP 等資訊"""
        mvcc_dev_info = cast(deviceList.pDeviceInfo[index], POINTER(MV_CC_DEVICE_INFO)).contents
        decode = self.decoding_char

        if mvcc_dev_info.nTLayerType in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
            logger.info("gige device: [%d]" % index)
            logger.info("device model name: %s" % decode(
                mvcc_dev_info.SpecialInfo.stGigEInfo.chModelName))

            nip1 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0xff000000) >> 24)
            nip2 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x00ff0000) >> 16)
            nip3 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x0000ff00) >> 8)
            nip4 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x000000ff)
            logger.info("current ip: %d.%d.%d.%d" % (nip1, nip2, nip3, nip4))
        elif mvcc_dev_info.nTLayerType == MV_USB_DEVICE:
            logger.info("u3v device: [%d]" % index)
            logger.info("device model name: %s" % decode(
                mvcc_dev_info.SpecialInfo.stUsb3VInfo.chModelName))
            logger.info("user serial number: %s" % decode(
                mvcc_dev_info.SpecialInfo.stUsb3VInfo.chSerialNumber))
        elif mvcc_dev_info.nTLayerType == MV_GENTL_CAMERALINK_DEVICE:
            logger.info("CML device: [%d]" % index)
            logger.info("device model name: %s" % decode(
                mvcc_dev_info.SpecialInfo.stCMLInfo.chModelName))
            logger.info("user serial number: %s" % decode(
                mvcc_dev_info.SpecialInfo.stCMLInfo.chSerialNumber))
        elif mvcc_dev_info.nTLayerType == MV_GENTL_CXP_DEVICE:
            logger.info("CXP device: [%d]" % index)
            logger.info("device model name: %s" % decode(
                mvcc_dev_info.SpecialInfo.stCXPInfo.chModelName))
            logger.info("user serial number: %s" % decode(
                mvcc_dev_info.SpecialInfo.stCXPInfo.chSerialNumber))
        elif mvcc_dev_info.nTLayerType == MV_GENTL_XOF_DEVICE:
            logger.info("XoF device: [%d]" % index)
            logger.info("device model name: %s" % decode(
                mvcc_dev_info.SpecialInfo.stXoFInfo.chModelName))
            logger.info("user serial number: %s" % decode(
                mvcc_dev_info.SpecialInfo.stXoFInfo.chSerialNumber))

    # ---------------- 取單一裝置資訊（給 HikCamera 用） ----------------
    @staticmethod
    def get_device_info(deviceList, index):
        """
        從 deviceList 中取出指定 index 的 MV_CC_DEVICE_INFO 結構，
        供 HikCamera(device_info) 使用。
        """
        if index >= deviceList.nDeviceNum:
            raise ValueError("device index %d out of range (found %d devices)"
                              % (index, deviceList.nDeviceNum))
        return cast(deviceList.pDeviceInfo[index], POINTER(MV_CC_DEVICE_INFO)).contents


# ---------------------------------------------------------------------------
# 主角：HikCamera class
# ---------------------------------------------------------------------------
class HikCamera:
    """
    封裝海康相機的 SDK 初始化、裝置列舉、開啟、參數設定、取像、存檔、關閉流程。

    內部會自動建立並管理一個 HikDeviceManager，負責 SDK 的初始化/反初始化與裝置列舉，
    所以外部只需要面對 HikCamera 這一個物件即可。

    用法 (with，自動釋放):
        with HikCamera(device_index=0, cfg=cfg) as hc:
            ok, img = hc.read()
            hc.save_image(img, save_type=1)

    用法 (手動釋放):
        hc = HikCamera(device_index=0, cfg=cfg)
        ok, img = hc.read()
        hc.save_image(img)
        hc.release()    # 一行關掉相機 + SDK
    """

    # Mono8 的像素格式碼（用於判斷是否為黑白相機）
    PIXEL_TYPE_MONO8 = 17301505

    def __init__(self, device_index, cfg: Config, mqtt: MqttBus):
        """
        :param device_index: 要開啟的裝置在列舉結果中的索引
        :param cfg: Config 物件，內含 runtime.camera.source 與 camera_params 等設定
        """
        self.device_index = device_index
        self.grab_timeout_ms = 5000

        # HikCamera 內部自己持有一個 HikDeviceManager，負責 SDK 生命週期與列舉裝置
        self.device_manager = HikDeviceManager()
        self.device_info = None   # 開啟後才會填入，供除錯/查詢用

        self.cam = MvCamera()
        self.cfg = cfg
        self.cfg_path = Path(cfg.source_config_path)  # supplied by load_profile_config
        self._is_sdk_initialized = False
        self._is_open = False
        self._is_grabbing = False
        self.stOutFrame = None
        self.dst_buffer_size = None
        self.dst_buffer = None
        self.dst_ptr = None

        # mqtt
        self.mqtt = mqtt

        device_count = HikCamera.list_available_devices()
        if self.cfg.runtime.camera.source >= device_count:
            raise ValueError(f"valid camera ID are {range(0, device_count + 1)}")

        try:
            self.open()
        except Exception:
            self.release()
            logger.error(traceback.format_exc())
            raise

        # --- parameter update
        self._config_dirty = False
        self._config_last_update = 0.0
        self._config_lock = threading.Lock()
        self.save_delay = 5.0

        self._config_save_thread = threading.Thread(
            target=self._config_save_worker,
            daemon=True
        )
        self._config_save_thread.start()

        # 亮度調節器
        #self.bright_ctrl = HikBrightnessController(
        #    self,
        #    target_fps=cfg.camera_params['hik']['AcquisitionFrameRate']['value'],
        #    exposure_min_us=cfg.camera_params['hik']['ExposureTime']['min'],
        #    gain_min_db=cfg.camera_params['hik']['Gain']['min'],
        #    gain_max_db=cfg.camera_params['hik']['Gain']['max'],
        #    **cfg.bright_ctrl
        #)

    # ---------------- 列舉裝置（不需要知道 HikDeviceManager 也能用） ----------------
    @classmethod
    def list_available_devices(cls):
        """
        列舉目前可用的裝置數量（並印出每台裝置的型號/序號等資訊），方便使用者
        決定要用哪個 device_index 來建立 HikCamera。

        內部會短暫初始化 SDK、列舉、再反初始化，跟之後 HikCamera(device_index=...).open()
        各自獨立，互不影響。

        :return: 找到的裝置數量 (int)
        """
        mgr = HikDeviceManager()
        mgr.initialize()
        try:
            device_list = mgr.enum_devices()
            return device_list.nDeviceNum
        finally:
            mgr.finalize()

    # ---------------- context manager 支援 ----------------
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        # 不吞掉例外，讓外層照常看到錯誤
        return False

    # ---------------- 開啟相機與設定參數 ----------------
    def open(self):
        """
        完整開啟流程：初始化 SDK → 列舉裝置 → 取得指定裝置 → 建立 handle →
        開裝置 → 設定參數 → 開始取流
        """
        # 1. 初始化 SDK（透過內部的 device_manager）
        self.device_manager.initialize()
        self._is_sdk_initialized = True

        # 2. 列舉裝置，取得指定 index 的裝置資訊
        device_list = self.device_manager.enum_devices()
        self.device_info = self.device_manager.get_device_info(device_list, self.device_index)

        # 3. 建立 handle
        ret = self.cam.MV_CC_CreateHandle(self.device_info)
        if ret != 0:
            raise RuntimeError("create handle fail! ret[0x%x]" % ret)

        # 4. 開裝置；若失敗，handle 已建立但裝置未開，要銷毀 handle 再往外丟例外
        ret = self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            self.cam.MV_CC_DestroyHandle()
            raise RuntimeError("open device fail! ret[0x%x]" % ret)
        self._is_open = True

        # ch:探测网络最佳包大小(只对GigE相机有效)
        if self.device_info.nTLayerType in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
            nPacketSize = self.cam.MV_CC_GetOptimalPacketSize()
            if int(nPacketSize) > 0:
                ret = self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", nPacketSize)
                if ret != 0:
                    logger.warning("Set Packet Size fail! ret[0x%x]" % ret)
            else:
                logger.warning("Get Packet Size fail! ret[0x%x]" % nPacketSize)

        # ch:设置触发模式为off；失敗時裝置已開，要關裝置 + 銷毀 handle 再丟例外
        ret = self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        if ret != 0:
            self.cam.MV_CC_CloseDevice()
            self._is_open = False
            self.cam.MV_CC_DestroyHandle()
            raise RuntimeError("set trigger mode fail! ret[0x%x]" % ret)

        # 設定相機參數
        #br = int(HikBrightnessController.set_golden(self.cfg.bright_ctrl['golden_img']))
        self.set_camera_parameters(display=True)
        self.list_all_camera_parameters()

        # 開始取流；失敗時同樣要關裝置 + 銷毀 handle 再丟例外
        ret = self.cam.MV_CC_StartGrabbing()
        if ret != 0:
            self.cam.MV_CC_CloseDevice()
            self._is_open = False
            self.cam.MV_CC_DestroyHandle()
            raise RuntimeError("start grabbing fail! ret[0x%x]" % ret)
        self._is_grabbing = True

        # 設定 "去馬賽克" 演算法
        ret = self.cam.MV_CC_SetBayerCvtQuality(1)
        if ret != 0:
            logger.warning(f"Set Bayer Cvt Quality fail! ret[0x{ret:x}]")

        # 創建必要 buffer
        self.stOutFrame = MV_FRAME_OUT()
        memset(byref(self.stOutFrame), 0, sizeof(self.stOutFrame))

        w = self.cfg.runtime.camera.width
        h = self.cfg.runtime.camera.height
        self.dst_buffer_size = w * h * 3
        self.dst_buffer = (c_ubyte * self.dst_buffer_size)()
        self.dst_ptr = cast(self.dst_buffer, POINTER(c_ubyte))

        return self

    def set_camera_parameters(self, params=None, display=True):
        """ 如果是透過指令的話, 一次只會有一個參數 """
        from_cmd = params is not None

        # command or config
        if from_cmd:
            logger.debug('=' * 25 + ' Set Camera Parameter by [command]' + '=' * 25)
            msg = params
            name = msg['control']
            info = self.cfg.camera_params['hik'].get(name)
            if info is None:
                logger.error(f'camera parameter [{name}] is not in the settable list !')
                return
            params = {f'{name}': info}
            params[name]['value'] = msg['value']
            logger.debug(f'new camera parameter: {params}')
        else:
            logger.debug('=' * 25 + ' Set Camera Parameter by [config]' + '=' * 25)
            params = self.cfg.camera_params['hik']

        # set
        # 記錄每個參數是否設定成功，失敗的參數不能拿去觸發存 config 流程
        set_success = {}

        for name, info in params.items():
            value = info['value']
            typ = info['type']

            if typ == 'float':
                ret = self.cam.MV_CC_SetFloatValue(name, value)
            elif typ == 'int':
                ret = self.cam.MV_CC_SetIntValue(name, value)
            elif typ == 'bool':
                ret = self.cam.MV_CC_SetBoolValue(name, value)
            elif typ == 'enum':
                ret = self.cam.MV_CC_SetEnumValue(name, value)
            elif typ == 'string':
                ret = self.cam.MV_CC_SetEnumValueByString(name, value)
            else:
                raise ValueError(f'invalid camera parameter type: {typ}')

            set_success[name] = (ret == 0)

            if ret == 0:
                logger.debug(f'Set [{name}] to {value} !')
            else:
                logger.warning(f'Set camera parameter [{name}] failed ! ret[0x{ret:x}]')

        logger.debug('=' * 60)
        # 逐項明細在 DEBUG（要看就把 app.py 檔案 sink 的 level 調成 DEBUG），
        # INFO 只留一行總結；失敗的參數上面已經各自 WARNING 過
        failed = [n for n, ok in set_success.items() if not ok]
        logger.info(
            f"[相機參數] 來源={'command' if from_cmd else 'config'} 設定 {len(set_success)} 項"
            f"（失敗 {len(failed)}{': ' + ', '.join(failed) if failed else ''}）: "
            + ', '.join(f"{n}={i['value']}" for n, i in params.items())
        )

        # 印出所有相機參數和有效的範圍值
        if display:
            self.display_camera_parameters()

        if from_cmd:
            if set_success.get(msg['control']):
                self._update_camera_config(msg['control'], msg['value'])
            else:
                logger.warning(
                    f"參數 [{msg['control']}] 設定失敗，不觸發存 config 流程，"
                    f"config.yaml 維持原本的值"
                )
        self.mqtt.publish_system({'type': 'CAMERA_PARAMS_DONE'})

    def reset_camera_parameters(self):
        data = _load_yaml(self.cfg_path)
        need_updates = []
        for name, info in data['camera_params']['hik'].items():
            default = info.get('default')
            if default:
                info['value'] = default
                need_updates.append({'control': name, 'value': default})

        self.cfg.camera_params['hik'] = data['camera_params']['hik']

        for params in need_updates:
            self.set_camera_parameters(params, True)

    def display_camera_parameters(self, params=None):
        """
        顯示相機參數的目前值與有效範圍（min/max/step，或 enum 的候選值列表）。

        :param params: 要查詢的參數字典，格式同 cfg.camera_params['hik']
                        （key=參數名, value=dict 含 'type'）。
                        若為 None，預設查詢 self.cfg.camera_params['hik'] 裡的所有參數。
        :return: dict，key=參數名，value=查到的資訊 dict（查詢失敗則為 None）
        """
        if not self._is_open:
            logger.warning("camera is not open, cannot query parameter range!")
            return {}

        if params is None:
            params = self.cfg.camera_params['hik']

        result = {}

        logger.debug('=' * 25 + f' Camera Parameter Range ' + '=' * 25)

        for name, info in params.items():
            typ = info['type']

            if typ == 'float':
                val = MVCC_FLOATVALUE()
                ret = self.cam.MV_CC_GetFloatValue(name, val)
                if ret == 0:
                    data = {'cur': val.fCurValue, 'min': val.fMin, 'max': val.fMax}
                    logger.debug(f"[{name}] cur={data['cur']}, min={data['min']}, max={data['max']}")
                else:
                    data = None
                    logger.warning(f"cannot read parameter [{name}], ret[0x{ret:x}]")

            elif typ == 'int':
                val = MVCC_INTVALUE_EX()
                ret = self.cam.MV_CC_GetIntValueEx(name, val)
                if ret == 0:
                    data = {'cur': val.nCurValue, 'min': val.nMin, 'max': val.nMax, 'step': val.nInc}
                    logger.debug(
                        f"[{name}] cur={data['cur']}, min={data['min']}, "
                        f"max={data['max']}, step={data['step']}"
                    )
                else:
                    data = None
                    logger.warning(f"cannot read parameter [{name}], ret[0x{ret:x}]")

            elif typ == 'bool':
                val = c_bool()
                ret = self.cam.MV_CC_GetBoolValue(name, val)
                if ret == 0:
                    data = {'cur': val.value}
                    logger.debug(f"[{name}] cur={data['cur']}")
                else:
                    data = None
                    logger.warning(f"cannot read parameter [{name}], ret[0x{ret:x}]")

            elif typ in ('enum', 'string'):
                val = MVCC_ENUMVALUE()
                ret = self.cam.MV_CC_GetEnumValue(name, val)
                if ret == 0:
                    supported = list(val.nSupportValue[:val.nSupportedNum])
                    data = {'cur': val.nCurValue, 'supported': supported}
                    logger.debug(f"[{name}] cur={data['cur']}, supported={data['supported']}")
                else:
                    data = None
                    logger.warning(f"cannot read parameter [{name}], ret[0x{ret:x}]")

            else:
                data = None
                logger.warning(f"unknown parameter type [{typ}] for [{name}], skip")

            result[name] = data

        logger.debug('=' * 78)
        return result

    def _read_feature_value(self, name):
        """用 Get*Value 讀單一參數的目前值，回傳 (型別, 字串)；讀不到回 None。
        只用 Get 類 API（取像中也能呼叫），跟 display_camera_parameters 一樣。"""
        bval = c_bool()
        if self.cam.MV_CC_GetBoolValue(name, bval) == 0:
            return 'bool', str(bool(bval.value))
        ival = MVCC_INTVALUE_EX()
        if self.cam.MV_CC_GetIntValueEx(name, ival) == 0:
            return 'int', str(ival.nCurValue)
        fval = MVCC_FLOATVALUE()
        if self.cam.MV_CC_GetFloatValue(name, fval) == 0:
            return 'float', repr(float(fval.fCurValue))
        eval_ = MVCC_ENUMVALUE()
        if self.cam.MV_CC_GetEnumValue(name, eval_) == 0:
            text = str(eval_.nCurValue)
            entry = MVCC_ENUMENTRY()
            entry.nValue = eval_.nCurValue
            if self.cam.MV_CC_GetEnumEntrySymbolic(name, entry) == 0:
                sym = HikDeviceManager.decoding_char(entry.chSymbolic)
                if sym:
                    text = f"{sym} ({eval_.nCurValue})"
            return 'enum', text
        sval = MVCC_STRINGVALUE()
        if self.cam.MV_CC_GetStringValue(name, sval) == 0:
            return 'string', HikDeviceManager.decoding_char(sval.chCurValue)
        return None

    def export_camera_features(self, xml_path):
        """把目前相機參數的「名稱 = 目前值」寫到 xml_path（純文字，副檔名 .xml 只是命名）。除錯用，回傳 (成功與否, 說明)。

        為什麼不用 MV_CC_FeatureSave：它在取像中呼叫會回 ret[0x80000003]（MV_E_CALLORDER，呼叫順序錯誤），
        開機時（StartGrabbing 之前）才能用。這裡改成對開機時解析出來的參數名稱逐一用 Get*Value 讀目前值，
        完全不碰取像。格式因此不是海康原生的 FeatureSave 輸出，不能拿去 FeatureLoad。

        先寫到暫存檔，成功才用 os.replace 換掉正式檔。不碰 config.yaml、不改任何相機參數，也不會丟例外。
        """
        tmp_path = f"{xml_path}.tmp"
        # 非阻塞：release() 正在跑 / 另一次匯出還沒結束 → 直接放棄，不要卡住呼叫的人
        if not HikCamera._feature_lock.acquire(blocking=False):
            return False, "相機忙碌中（正在釋放或另一次匯出），略過"
        try:
            if not self._is_open:
                return False, "相機尚未開啟"
            names = list(getattr(self, "_feature_names", None) or [])
            # config 裡的參數（ExposureTime、Gain…）一定要列：開機的 FeatureSave 快照不見得每個都有
            # （GenApi 只存「可存檔」的節點），名稱清單漏了就整項消失
            try:
                for n in (self.cfg.camera_params.get('hik') or {}):
                    if n not in names:
                        names.append(n)
            except Exception:
                pass
            if not names:
                return False, "沒有參數名稱清單（開機時的參數列舉失敗），無法匯出"
            lines = []
            skipped = 0
            skipped_names = []
            for name in names:
                try:
                    got = self._read_feature_value(name)
                except Exception:
                    got = None
                if got is None:
                    skipped += 1
                    skipped_names.append(name)
                    continue
                typ, text = got
                lines.append(f"{name}\t{text}\t# {typ}")
            if not lines:
                return False, f"{len(names)} 個參數一個都讀不到"
            header = [
                f"# camera features snapshot  {time.strftime('%Y-%m-%d %H:%M:%S')}",
                f"# name<TAB>current value<TAB># type    (read via Get*Value; {len(lines)} read, {skipped} skipped)",
            ]
            footer = [f"# skipped (read failed): {', '.join(skipped_names)}"] if skipped_names else []
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write("\n".join(header + lines + footer) + "\n")
            os.replace(tmp_path, xml_path)
            return True, f"{xml_path}（{len(lines)} 項，略過 {skipped} 項）"
        except OSError as e:
            return False, f"寫檔失敗：{e}"
        finally:
            HikCamera._feature_lock.release()
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass

    def _features_xml_path(self):
        """相機參數快照的存放路徑：<camera_xml.root_dir>/camera_features_YYYYMMDD.xml
        （跟 cmd/camera_xml 匯出的同一個檔，同一天只留最新的）。

        資料夾建不起來（沒掛載、沒權限）時退回系統暫存資料夾：開機流程不能因為存快照而失敗。
        """
        import tempfile
        name = f"camera_features_{time.strftime('%Y%m%d')}.xml"
        try:
            root = getattr(getattr(self.cfg, "camera_xml", None), "root_dir", None) or "/mnt/reserved/camera_params"
            d = Path(str(root))
            d.mkdir(parents=True, exist_ok=True)
            return str(d / name)
        except Exception as e:
            fallback = Path(tempfile.gettempdir()) / name
            logger.warning(f"camera_xml 資料夾無法使用 ({e!r})，相機參數快照改存 {fallback}")
            return str(fallback)

    def list_all_camera_parameters(self, xml_path=None):
        """
        列出相機所有可用參數（非僅 config 中列出的）。

        xml_path 不給 = 存到 camera_xml.root_dir（見 _features_xml_path），不再寫到程式的工作目錄。

        做法：
        1. 用 MV_CC_FeatureSave 匯出目前參數快照（注意：這其實是海康的
        GenApi persistence 純文字檔，不是完整 XML feature tree，
        只包含「參數名稱 + 目前值」，不含型別/範圍資訊）。
        2. 從檔案解析出參數名稱清單。
        3. 對每個名稱逐一嘗試 Get*Value API 探測型別。
        4. 複用 display_camera_parameters 查詢完整的 cur/min/max/step 等資訊。
        """
        if not self._is_open:
            logger.warning("camera is not open, cannot query parameter range!")
            return {}

        if xml_path is None:
            xml_path = self._features_xml_path()
        ret = self.cam.MV_CC_FeatureSave(xml_path)
        if ret != 0:
            logger.warning(f"cannot dump camera feature snapshot, ret[0x{ret:x}]")
            return {}

        names = self._parse_param_names(xml_path)
        logger.debug(f"found {len(names)} candidate parameter names")
        self._feature_names = names   # cmd/camera_xml 匯出時用這份名稱清單逐一讀目前值

        if not names:
            logger.warning("no parameter name parsed, check file format manually")
            return {}

        params = {}
        for name in names:
            typ = self._probe_param_type(name)
            if typ:
                params[name] = {'type': typ}
            else:
                logger.debug(f"cannot resolve type for parameter [{name}], skip")

        logger.debug(f"resolved {len(params)} / {len(names)} parameters with known type")

        return self.display_camera_parameters(params)

    def _parse_param_names(self, path):
        """從 GenApi persistence 純文字檔解析出參數名稱清單（去除註解與空行）。"""
        names = []
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                # 假設格式："ParamName"    Value  或  ParamName   Value
                # 若實際格式不同，請依 sample lines 調整這個 regex
                m = re.match(r'^"?([A-Za-z_][A-Za-z0-9_]*)"?\s', line)
                if m:
                    names.append(m.group(1))
        return sorted(set(names))

    def _probe_param_type(self, name):
        """依序嘗試 bool / int / float / enum 的 Get 方法，回傳第一個成功的型別。"""
        val = c_bool()
        if self.cam.MV_CC_GetBoolValue(name, val) == 0:
            return 'bool'

        val = MVCC_INTVALUE_EX()
        if self.cam.MV_CC_GetIntValueEx(name, val) == 0:
            return 'int'

        val = MVCC_FLOATVALUE()
        if self.cam.MV_CC_GetFloatValue(name, val) == 0:
            return 'float'

        val = MVCC_ENUMVALUE()
        if self.cam.MV_CC_GetEnumValue(name, val) == 0:
            return 'enum'

        return None

    def _update_camera_config(self, key: str, value) -> None:
        """
        更新 config.yaml 文件中的 camera 參數
        """
        param_rules = self.cfg.camera_params['hik']
        if key not in param_rules:
            logger.warning(f"參數 '{key}' 不在允許修改，已略過")
            return False

        rule = param_rules[key]
        valid_value = value
        try:
            if rule["type"] == 'string':
                valid_value = str(value).strip()
                if valid_value not in rule["allowed"]:
                    logger.warning(f"參數 '{key}' 的值 '{valid_value}' 不合法，允許的值: {rule['allowed']}")
                    return
            elif rule["type"] == 'float':
                valid_value = float(value)
                if valid_value < rule["min"] or valid_value > rule["max"]:
                    logger.warning(f"參數 '{key}' 的值 '{valid_value}' 超出範圍 ({rule['min']} ~ {rule['max']})")
                    return
        except ValueError:
            logger.error(f"參數 '{key}' 的數值型態錯誤 (無法轉換為 {rule['type'].__name__})")

        self.set_save_config_flag()

        rule['value'] = value
        logger.info(f"[MEMORY UPDATE] the camera parameter [{key}]'s value to {value} !")
        logger.debug(f'new camera config: {self.cfg.camera_params["hik"]}')

    def _config_save_worker(self):
        logger.success('start config update thread!')

        while self._is_open:
            try:
                need_save = False

                with self._config_lock:
                    if (
                        self._config_dirty
                        and time.time() - self._config_last_update >= self.save_delay
                    ):
                        self._config_dirty = False
                        need_save = True

                if need_save:
                    self._save_camera_config()

                time.sleep(0.1)
            except:
                logger.error(traceback.format_exc())

    # ---------------- 取像 ----------------
    def read(self):
        """
        使用 MV_CC_GetImageBuffer 取一張影像（SDK 內部管理 buffer，不自行配置）。
        取得後立刻把資料複製出來（string_at 會做記憶體複製），再呼叫
        MV_CC_FreeImageBuffer 把 buffer 還給 SDK，避免持有 SDK 內部記憶體的參照。

        每次呼叫都使用全新的 MV_FRAME_OUT() 結構（而不是共用同一個 instance attribute），
        避免任何「結構殘留上一輪資料」的可能性。

        回傳已經做好色彩空間轉換的 numpy array (BGR 或 Mono)。
        對應到 frame_info 的部分以 self._last_frame_info 暴露給外部（含寬高、幀號、像素格式）。
        """
        stOutFrame = self.stOutFrame

        ret = self.cam.MV_CC_GetImageBuffer(stOutFrame, self.grab_timeout_ms)
        if ret != 0 or not stOutFrame.pBufAddr:
            logger.warning("MV_CC_GetImageBuffer failed! ret[0x%x]" % ret)
            return False, None

        try:
            width = stOutFrame.stFrameInfo.nWidth
            height = stOutFrame.stFrameInfo.nHeight
            pixel_type = stOutFrame.stFrameInfo.enPixelType
            frame_len = stOutFrame.stFrameInfo.nFrameLen
            frame_id = stOutFrame.stFrameInfo.nFrameNum

            w = self.cfg.runtime.camera.width
            h = self.cfg.runtime.camera.height
            if width != w or height != h:
                logger.error(f'frame size is different from setting ! real frame size: {w, h}')
                return False, None

            logger.trace(f'stOutFrame.stFrameInfo.nWidth: {width}')
            logger.trace(f'stOutFrame.stFrameInfo.nHeight: {height}')
            logger.trace(f'stOutFrame.stFrameInfo.enPixelType: {pixel_type}')
            logger.trace(f'stOutFrame.stFrameInfo.nFrameLen: {frame_len}')
            logger.trace(f'stOutFrame.stFrameInfo.nFrameNum: {frame_id}')

            stConvertParam = MV_CC_PIXEL_CONVERT_PARAM()
            memset(byref(stConvertParam), 0, sizeof(stConvertParam))

            src_ptr = cast(stOutFrame.pBufAddr, POINTER(c_ubyte))

            stConvertParam.nWidth = width
            stConvertParam.nHeight = height
            stConvertParam.pSrcData = src_ptr
            stConvertParam.nSrcDataLen = frame_len
            stConvertParam.enSrcPixelType = pixel_type  # 原始 Bayer 格式
            stConvertParam.enDstPixelType = PixelType_Gvsp_BGR8_Packed       # 目標格式,給 OpenCV 用 BGR

            # 計算目的端 buffer 大小,並配置
            stConvertParam.pDstBuffer = self.dst_ptr
            stConvertParam.nDstBufferSize = self.dst_buffer_size

            ret = self.cam.MV_CC_ConvertPixelType(stConvertParam)
            if ret != 0:
                logger.error(f"Convert Pixel Type failed ! ret[0x{ret:x}]")
                return False, None

            img_out = np.frombuffer(self.dst_buffer, dtype=np.uint8).copy()
            img_out = img_out.reshape(height, width, 3)
            #img_out = equalize(img_out)

            # 亮度調節
            #self.bright_ctrl.step(img_out)

        finally:
            ret = self.cam.MV_CC_FreeImageBuffer(stOutFrame)
            if ret != 0:
                logger.error(f"Free Image Buffer failed ! ret[0x{ret:x}]")
                return False, None

        return img_out is not None, img_out

    # ---------------- 存檔 ----------------
    def save_image(self, img, save_type=4, file_path=None):
        """
        將 read() 回傳的影像存成檔案。

        :param img: numpy array 影像（BGR 或灰階）
        :param save_type: 0-raw(不支援於此函式,請用 save_raw), 1-jpg, 2-bmp, 3-tif, 4-png
        :param file_path: 自訂檔名；None 則自動依寬高與幀號命名
        """
        ext_map = {1: ".jpg", 2: ".bmp", 3: ".tif", 4: ".png"}
        ext = ext_map.get(int(save_type), ".png")

        if file_path is None:
            fi = getattr(self, "_last_frame_info", None)
            if fi is not None:
                file_path = "Image_w%d_h%d_fn%d%s" % (fi.nWidth, fi.nHeight, fi.nFrameNum, ext)
            else:
                file_path = "Image%s" % ext

        img_to_save = img
        cv2.imwrite(file_path, img_to_save)

        logger.success("影像已完美生成，路徑：%s" % file_path)
        return file_path

    def isOpened(self):
        return self._is_open

    # ---------------- 關閉相機 ----------------
    # 匯出相機參數 xml（export_camera_features）與 release() 共用的鎖：匯出進行中不要銷毀 handle。
    # 放在 class 層級：__init__ 的 open() 失敗時會直接呼叫 release()，那時實例屬性還沒建好。
    _feature_lock = threading.Lock()

    def release(self):
        """
        完整關閉流程：停止取流 → 關閉裝置 → 銷毀 handle → 反初始化 SDK
        任何步驟失敗都不中斷，盡量釋放所有資源（相機 + SDK 都會處理）。

        若正好有一次 export_camera_features 在跑，最多等 3 秒讓它結束；等不到也照樣釋放，不會卡住關機。
        """
        got = HikCamera._feature_lock.acquire(timeout=3.0)
        try:
            self._release_impl()
        finally:
            if got:
                HikCamera._feature_lock.release()

    def _release_impl(self):
        if self._is_grabbing:
            ret = self.cam.MV_CC_StopGrabbing()
            if ret != 0:
                logger.warning("stop grabbing fail! ret[0x%x]" % ret)
            self._is_grabbing = False

        if self._is_open:
            ret = self.cam.MV_CC_CloseDevice()
            if ret != 0:
                logger.warning("close device fail! ret[0x%x]" % ret)
            self._is_open = False

        self.cam.MV_CC_DestroyHandle()

        # 連同 SDK 一起反初始化，外部只需呼叫這一個 release() 就能釋放乾淨
        if self._is_sdk_initialized:
            self.device_manager.finalize()
            self._is_sdk_initialized = False
        logger.success('release the camera !')

    def set_save_config_flag(self):
        with self._config_lock:
            self._config_dirty = True
            self._config_last_update = time.time()
            logger.warning(f'camera config is updated, new config will be saved in {self.save_delay} (s) !')

    def _save_camera_config(self):
        """把相機參數現值寫回這個 profile 的 config.yaml。

        2026-09-16：舊版在 profile_name 有值時改存 runtime.local.yaml，但
        runtime.local.yaml 的 override 在載入時會蓋掉 config.yaml，導致
        「更新了 config.yaml 的相機參數卻沒生效」，而且完全沒有提示。
        同一份 config.yaml 的 reset_camera_parameters() 與 App 的唯讀載入
        本來就都認 config.yaml，所以統一落地在這裡（跟 save_preset_roi 一致）。
        runtime.local.yaml 現在只負責選品牌，舊資料由
        profile_config.migrate_legacy_runtime_local() 一次性搬回來。
        """
        tmp_path = self.cfg_path.with_stem('tmp_' + self.cfg_path.stem)
        data = _load_yaml(self.cfg_path)
        data['camera_params']['hik'] = self.cfg.camera_params['hik']
        with open(tmp_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(data, f, indent=4, allow_unicode=True, sort_keys=False)
        os.replace(tmp_path, self.cfg_path)
        logger.success(f"[FILE UPDATE] saved the {self.cfg_path} !")


# -- coding: utf-8 --

"""
HikBrightnessController
=====================
持續追蹤模式的亮度校正器：透過調整海康相機的 ExposureTime / Gain，
讓待測畫面的亮度逼近 golden 圖，並保證曝光時間不會超過「目標 FPS 所允許的上限」。

使用前提：
    - ExposureAuto / GainAuto 必須設為 "Off"，交由本 class 手動控制。
      (Once 會自動收斂一次後跳回 Off，Continuous 會一直自動調整，
       兩者都會跟本 class 的閉迴路邏輯互搶控制權，故一律不用。)
    - 沿用 HikCamera 既有的 MV_CC_GetFloatValue / MV_CC_SetFloatValue /
      MV_CC_SetEnumValueByString API 慣例，直接複用同一個已開啟的 cam handle。
"""


class HikBrightnessController:
    def __init__(self, hik_camera: HikCamera, golden_img, roi=None, target_fps=30.0,
                 exposure_min_us=100.0, exposure_safety_margin=0.85,
                 gain_min_db=0.0, gain_max_db=20.0,
                 tolerance=3.0, max_step_ratio=2.0,
                 overexposed_guard=0.3, underexposed_guard=0.3,
                 check_interval=10,
                 crtl_interval=1
    ):
        """
        :param hik_camera: 已經 open() 完成的 HikCamera 實例 (借用它的 self.cam 與 self.read())
        :param golden_img: golden sample
        :param roi: (x1, y1, x2, y2)，None 代表用全畫面計算亮度統計
        :param target_fps: 你要求的最低可接受 FPS，用來反推曝光時間上限
        :param exposure_min_us: 曝光時間下限 (us)，避免調到相機支援範圍以下
        :param exposure_safety_margin: 曝光時間上限 = frame_period * 這個比例，
               預留給 readout / 傳輸等額外開銷，避免曝光頂滿導致實際 FPS 掉到目標值以下
        :param gain_min_db / gain_max_db: gain 可調範圍 (dB)，超過上限雜訊會太明顯，依相機實測調整
        :param tolerance: 平均亮度誤差在這個範圍內視為已收斂，不再調整
        :param max_step_ratio: 單次調整的最大倍率，避免比例回饋一次跳太多造成震盪
        :param overexposed_guard / underexposed_guard: 過曝/死黑像素比例超過這個門檻，
               就停止往那個方向繼續調整 (防呆，避免對著已經飽和的畫面持續硬調)
        :param check_interval: 最短觸發檢查亮度是否符合的間隔
        :param crtl_interval: 最短觸發調整的間隔
        """
        self.hc = hik_camera
        self.cam = hik_camera.cam
        self.roi = roi

        self.exposure_min_us = exposure_min_us
        self.max_exposure_us = self._compute_max_exposure_us(target_fps, exposure_safety_margin)
        self.gain_min_db = gain_min_db
        self.gain_max_db = gain_max_db

        self.tolerance = tolerance
        self.max_step_ratio = max_step_ratio
        self.overexposed_guard = overexposed_guard
        self.underexposed_guard = underexposed_guard
        self.check_interval = check_interval
        self.crtl_interval = crtl_interval

        self.last_check_time = time.time()
        self.last_ctrl_time = time.time()
        self.target_mean = None
        self.golden_stats = None
        self._converged = None  # None: 尚未跑過 step()，True/False: 上一次 step() 的收斂狀態

        #self._configure_manual_mode()
        self._set_golden(golden_img)

        logger.success(
            f'初始化完成: 目標亮度: {self.target_mean}'
            #f'exposure range=[{self.exposure_min_us}, {self.max_exposure_us:.1f}] us, '
            #f'gain range=[{self.gain_min_db}, {self.gain_max_db}] dB'
        )

    # ---------------- 曝光評價 ----------------
    @staticmethod
    def evaluate_exposure(img, roi=None):
        t0 = time.time()
        if img.ndim == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if roi is not None:
                x1, y1, x2, y2 = roi
                gray = gray[y1:y2, x1:x2]
        else:
            gray = img

        total_pixels = gray.size
        t1 = time.time()
        logger.info(f'[evaluate exposure] {t1 - t0:.3f} (s)')
        return {
            'mean': float(gray.mean()),
            'std': float(gray.std()),
            'overexposed_ratio': float(np.sum(gray >= 250) / total_pixels),
            'underexposed_ratio': float(np.sum(gray <= 5) / total_pixels),
        }

    # ---------------- 設定 golden 目標 ----------------
    @staticmethod
    def set_golden(path):
        golden_img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        golden_stats = HikBrightnessController.evaluate_exposure(golden_img)
        target_mean = int(round(golden_stats['mean']))
        logger.success(f'根據 golden image: {path}, 目標亮度值 = {target_mean}')
        return target_mean

    def _set_golden(self, path):
        golden_img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        self.golden_stats = self.evaluate_exposure(golden_img)
        self.target_mean = self.golden_stats['mean']
        self.set_brightness()

    # ---------------- 初始化：關掉相機自己的自動曝光/增益 ----------------
    def _configure_manual_mode(self):
        """
        ExposureAuto / GainAuto 一律設 Off，交給本 class 手動控制。
        Once 只會自動調一次後跳回 Off、且過程中完全不受我們控制；
        Continuous 會持續自己調整，兩者都會跟這裡的閉迴路演算法互搶控制權。
        """
        for name in ('ExposureAuto', 'GainAuto'):
            ret = self.cam.MV_CC_SetEnumValueByString(name, 'Off')
            if ret != 0:
                logger.warning(f'Set [{name}] to Off failed! ret[0x{ret:x}]')
            else:
                logger.success(f'Set [{name}] to Off (manual control)')

    # ---------------- FPS -> 曝光時間上限 ----------------
    @staticmethod
    def _compute_max_exposure_us(target_fps, safety_margin):
        """
        曝光時間直接吃掉每一幀的時間預算，frame_period >= exposure_time + overhead。
        safety_margin 抓一點餘裕給 readout/傳輸/觸發延遲，避免曝光頂滿導致
        實際 FPS 掉到 target_fps 以下。
        """
        frame_period_us = 1000000.0 / target_fps
        return frame_period_us * safety_margin

    # ---------------- 曝光/增益 get/set (符合海康 API) ----------------
    def get_exposure_us(self):
        val = MVCC_FLOATVALUE()
        ret = self.cam.MV_CC_GetFloatValue("ExposureTime", val)
        if ret != 0:
            raise RuntimeError(f'Get ExposureTime failed! ret[0x{ret:x}]')
        return val.fCurValue

    def set_exposure_us(self, value):
        value = float(np.clip(value, self.exposure_min_us, self.max_exposure_us))
        ret = self.cam.MV_CC_SetFloatValue("ExposureTime", value)
        if ret != 0:
            logger.warning(f'Set ExposureTime to {value:.1f} failed! ret[0x{ret:x}]')
        else:
            logger.info(f'Set ExposureTime = {value:.1f} us')
            self.hc.set_save_config_flag()
        return value

    def get_gain_db(self):
        val = MVCC_FLOATVALUE()
        ret = self.cam.MV_CC_GetFloatValue("Gain", val)
        if ret != 0:
            raise RuntimeError(f'Get Gain failed! ret[0x{ret:x}]')
        return val.fCurValue

    def set_gain_db(self, value):
        value = float(np.clip(value, self.gain_min_db, self.gain_max_db))
        ret = self.cam.MV_CC_SetFloatValue("Gain", value)
        if ret != 0:
            logger.warning(f'Set Gain to {value:.2f} failed! ret[0x{ret:x}]')
        else:
            logger.info(f'Set Gain = {value:.2f} dB')
            self.hc.set_save_config_flag()
        return value

    def get_brightness(self):
        val = MVCC_FLOATVALUE()
        ret = self.cam.MV_CC_GetIntValue("Brightness", val)
        if ret != 0:
            raise RuntimeError(f'Get Brightness failed! ret[0x{ret:x}]')
        return val.fCurValue

    def set_brightness(self):
        value = int(self.target_mean)
        cur = self.get_brightness()
        if cur == value:
            logger.warning(f'亮度值已經是 {value}, 所以不進行調整 !')
            return

        ret = self.cam.MV_CC_SetIntValue("Brightness", value)
        if ret != 0:
            logger.warning(f'Set ExposureTime to {value:.1f} failed! ret[0x{ret:x}]')
        else:
            logger.info(f'Set ExposureTime = {value:.1f} us')
            self.hc.set_save_config_flag()
        return value

    # ---------------- 持續追蹤：每次呼叫最多調整一次 ----------------
    def step(self, frame):
        """
        單次呼叫：評估目前亮度、若偏離 target 超過 tolerance 就調整一次 exposure/gain。
        設計成不內建迴圈，讓你自己的主 while True 每 frame (或每 N frame) 呼叫一次，
        才不會卡住偵測流程；要收斂通常需要連續呼叫個幾次 step()。

        :param frame: 若已經有現成的 frame (例如主迴圈剛 read() 完)，可直接傳入避免重複取像；
                      傳 None 則自己呼叫 self.hc.read() 取一張。
        :return: 這次評估的 exposure stats dict，若取像失敗回傳 None
        """
        if self.target_mean is None:
            raise RuntimeError('尚未設定 golden 圖，請先呼叫 set_golden()')

        stats = self.evaluate_exposure(frame, self.roi)
        current_mean = stats['mean']
        error = self.target_mean - current_mean

        if abs(error) <= self.tolerance:
            self._converged = True
            logger.trace(f'亮度已收斂: mean={current_mean:.2f} target={self.target_mean:.2f}')
            return stats

        self._converged = False

        # 飽和防呆：已經大量過曝/死黑就別再往那個方向硬調，避免無效調整或震盪
        if self.overexposed_guard and error > 0 and stats['overexposed_ratio'] > self.overexposed_guard:
            logger.warning('目前畫面已大量過曝，暫停繼續增加亮度')
            return stats
        if self.underexposed_guard and error < 0 and stats['underexposed_ratio'] > self.underexposed_guard:
            logger.warning('目前畫面已大量死黑，暫停繼續降低亮度')
            return stats

        exposure = self.get_exposure_us()
        gain = self.get_gain_db()

        # 比例回饋：亮度在未飽和區間內大致跟 exposure * gain_linear 成正比
        ratio = self.target_mean / max(current_mean, 1e-3)
        ratio = float(np.clip(ratio, 1.0 / self.max_step_ratio, self.max_step_ratio))

        if exposure < self.max_exposure_us or ratio < 1.0:
            # 優先動 exposure (訊噪比較好)：還沒頂到 FPS 上限，或現在要調暗 (調暗不受 FPS 限制)
            new_exposure = float(np.clip(exposure * ratio, self.exposure_min_us, self.max_exposure_us))

            if new_exposure == exposure and ratio > 1.0:
                # exposure 已頂到上限但還想調亮，改動 gain (最後手段，雜訊較大)
                new_gain = gain + 20 * np.log10(ratio)
                self.set_gain_db(new_gain)
            else:
                self.set_exposure_us(new_exposure)
        else:
            # exposure 已在上限，全交給 gain
            new_gain = gain + 20 * np.log10(ratio)
            self.set_gain_db(new_gain)

        logger.info(
            f'調整前 mean={current_mean:.2f} target={self.target_mean:.2f} '
            f'error={error:.2f} -> exposure={self.get_exposure_us():.1f}us '
            f'gain={self.get_gain_db():.2f}dB'
        )

        #self._flush()

        return stats

    @property
    def is_converged(self):
        """
        上一次 step() 呼叫是否已在 tolerance 內收斂。
        尚未呼叫過 step() 之前回傳 None。
        """
        return self._converged

    def _flush(self):
        for _ in range(self.flush_frames):
            self.hc.read()


def equalize(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    result = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    return result

# ---------------------------------------------------------------------------
# main：互動式選擇裝置，開啟、取一張圖、存檔
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        USE_MMR = False

        logger.remove()
        logger.add(sys.stderr, level='INFO')

        # 步驟 1：列舉裝置數量，讓使用者看清楚有哪些相機可選
        # （HikCamera 內部會自己用它的 HikDeviceManager 完成，外部不需要碰到那個名字）

        import argparse
        from profile_config import load_profile_config
        parser = argparse.ArgumentParser()
        parser.add_argument('--profile', choices=['yoshinoya', 'suzumo'])
        args = parser.parse_args()
        cfg = load_profile_config(Path(__file__).resolve().parents[1], args.profile)
        device_count = HikCamera.list_available_devices()
        class_names = [c.name for c in cfg.classes]

        if USE_MMR:
            mmr = Rotated_RTMDET(
                path=cfg.runtime.model.object_det,
                classes=class_names,
                conf_thresh=cfg.thresholds.ai_conf,
                iou_thresh=cfg.thresholds.ai_iou,
                input_wh=cfg.runtime.model.object_det_input_wh,
                pad_mode=cfg.runtime.model.object_det_pad,
            )
        else:
            mmr = None

        # 如果不想用 with，也可以這樣手動寫，效果一樣:
        hc = HikCamera(cfg.runtime.camera.source, cfg=cfg)
        i = 0
        while True:
            ok, img = hc.read()
            if mmr is not None:
                plotted, boxes = mmr.detect(img, True)
            i += 1
            logger.info(f'第 {i} frame')
        hc.release()   # 一行同時關閉相機 + 反初始化 SDK

    except Exception as e:
        logger.error(e)
