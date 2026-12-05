'''
insatll pypylon and opencv-python
run in cmd :
pip install  -i https://mirrors.zju.edu.cn/pypi/web/simple pypylon opencv-python
'''
from pypylon import pylon
from pypylon import genicam
import sys
import cv2
import os
import numpy as np
from datetime import datetime
# ================================================================================
# Grab images from the first camera,presss 's' to save a image, press 'q' to quit
# ================================================================================

default_cameraSettings = {
    'r_balance': 1,
    'g_balance': 1,
    'b_balance': 1,
    'gain_db': 0.0,
    # 与 pylon Viewer 中 Exposure Time [us] = 10000 一致，即 10 毫秒。
    'exposure_time': 10000.0,
    'PixelFormat': 'RGB8',
    'gamma': 1.0

}


def OpenFirstCamera():
    devices = pylon.TlFactory.GetInstance().EnumerateDevices()
    if(len(devices) == 0):
        return None
    camera = pylon.InstantCamera(
        pylon.TlFactory.GetInstance().CreateDevice(devices[0]))
    camera.Open()
    return camera


def OpenCameraBySerialnumber(required_serial_number):
    devices = pylon.TlFactory.GetInstance().EnumerateDevices()
    for device in devices:
        if device.GetSerialNumber() == required_serial_number:
            camera = pylon.InstantCamera(
                pylon.TlFactory.GetInstance().CreateDevice(device))
            camera.Open()
            return camera
    return None


def SetCamera(camera, cameraSettings):
    # UserSetLoad 会把相机恢复成默认用户集，必须最先执行。
    # 写在它后面的曝光、增益和伽马才会留下来。
    camera.UserSetSelector.SetValue("Default")
    camera.UserSetLoad.Execute()

    camera.PixelFormat.SetValue(cameraSettings['PixelFormat'])
    camera.BalanceWhiteAuto.SetValue("Off")
    camera.BalanceRatioSelector.SetValue("Red")
    camera.BalanceRatio.SetValue(cameraSettings['r_balance'])
    camera.BalanceRatioSelector.SetValue("Green")
    camera.BalanceRatio.SetValue(cameraSettings['g_balance'])
    camera.BalanceRatioSelector.SetValue("Blue")
    camera.BalanceRatio.SetValue(cameraSettings['b_balance'])

    # 指导书：关闭自动曝光，再写入固定曝光时间（微秒）。
    camera.ExposureAuto.SetValue("Off")
    camera.ExposureTime.SetValue(cameraSettings['exposure_time'])

    # 指导书：关闭自动增益，Gain 固定为 0.0 dB。
    camera.GainAuto.SetValue("Off")
    camera.Gain.SetValue(cameraSettings['gain_db'])

    # 指导书：Gamma = 1.0。有的机型要先打开 GammaEnable，节点不存在时不影响取图。
    try:
        camera.GammaEnable.SetValue(True)
    except genicam.GenericException:
        pass
    try:
        camera.Gamma.SetValue(cameraSettings['gamma'])
    except genicam.GenericException as exc:
        print("这台相机没有可写的 Gamma 节点，已跳过:", exc)


def GrabArrayToBgr(camera, grab_array):
    # OpenCV 的显示、画线和 BGR 转灰度都要求三通道 BGR。
    pixel_format = camera.PixelFormat.GetValue()
    if pixel_format == "RGB8":
        return cv2.cvtColor(grab_array, cv2.COLOR_RGB2BGR)
    if pixel_format == "BGR8":
        return grab_array
    bayer_code = {
        "BayerRG8": cv2.COLOR_BAYER_RG2BGR,
        "BayerBG8": cv2.COLOR_BAYER_BG2BGR,
        "BayerGB8": cv2.COLOR_BAYER_GB2BGR,
        "BayerGR8": cv2.COLOR_BAYER_GR2BGR,
    }.get(pixel_format)
    if bayer_code is not None:
        return cv2.cvtColor(grab_array, bayer_code)
    if "YCbCr422" in pixel_format or "YUV422" in pixel_format:
        rgb = Ycbcr422_to_rgb(grab_array)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if grab_array.ndim == 2:
        return cv2.cvtColor(grab_array, cv2.COLOR_GRAY2BGR)
    raise RuntimeError("未处理的像素格式: " + pixel_format)


def Ycbcr422_to_rgb(ycbcr422):
    height, width, _ = ycbcr422.shape
    y_plane = ycbcr422[:, :, 0]
    cbcr_plane = ycbcr422[:, :, 1]

    cb_plane = np.zeros((height, width), dtype=np.uint8)
    cr_plane = np.zeros((height, width), dtype=np.uint8)

    cb_plane[:, ::2] = cbcr_plane[:, ::2]
    cr_plane[:, ::2] = cbcr_plane[:, 1::2]
    cb_plane[:, 1::2] = cbcr_plane[:, ::2]
    cr_plane[:, 1::2] = cbcr_plane[:, 1::2]

    ycbcr_full = np.dstack((y_plane, cb_plane, cr_plane))
    rgb = cv2.cvtColor(ycbcr_full, cv2.COLOR_YCrCb2RGB)
    return rgb


def PrintInfo(camera):
    print("---------------------INFO OF CAMERA-----------------------")
    print("camera Model:", camera.GetDeviceInfo().GetModelName())
    print("Series_Number:", camera.GetDeviceInfo().GetSerialNumber())
    camera.BalanceRatioSelector.SetValue("Red")
    print("White Balance R:", camera.BalanceRatio.Value)
    camera.BalanceRatioSelector.SetValue("Green")
    print("White Balance G:", camera.BalanceRatio.Value)
    camera.BalanceRatioSelector.SetValue("Blue")
    print("White Balance_B:", camera.BalanceRatio.Value)
    try:
        print("Gamma Value: ", camera.Gamma.Value)
    except genicam.GenericException:
        print("Gamma Value: 节点不可读")
    print("Exposure Time:", camera.ExposureTime.GetValue(), "us")
    print("Gain:", camera.Gain.Value, "dB")

    print("---------------------FINISH-----------------------")


if __name__ == '__main__':
    folder_name = datetime.now().strftime("%Y-%m-%d_%H-%M")
    save_root = os.path.join(os.getcwd(), f"{folder_name}/")
    exitCode = 0
    try:
        Img = pylon.PylonImage()
        camera = OpenFirstCamera()
        if camera is None:
            print("WRONG,no camera connected")
            print("请确认相机已连接，并关闭 pylon Viewer，否则相机会被占用。")
            sys.exit(1)
        SetCamera(camera, default_cameraSettings)
        PrintInfo(camera)
        '''The parameter MaxNumBuffer can be used to control the count of buffers
        allocated for grabbing. The default value of this parameter is 10.'''
        # camera.MaxNumBuffer = 5

        '''The camera device is parameterized with a default configuration which
        sets up free-running continuous acquisition.'''
        camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

        image_count = 0
        while camera.IsGrabbing():
            # Wait for an image and then retrieve it. A timeout of 5000 ms is used.
            grabResult = camera.RetrieveResult(
                5000, pylon.TimeoutHandling_ThrowException)
            if grabResult.GrabSucceeded():
                # Access the image data.
                img = GrabArrayToBgr(camera, grabResult.Array)
                cv2.imshow('Grabbed Image', cv2.resize(
                    img, None, None, fx=0.2, fy=0.2))
                k = cv2.waitKey(1)
                if(k == ord('s') or k == ord('S')):
                    os.makedirs(save_root, exist_ok=True)
                    filename = "{}/image_{:04}.png".format(
                        save_root, image_count)
                    Img.AttachGrabResultBuffer(grabResult)
                    Img.Save(pylon.ImageFileFormat_Png, filename)
                    image_count += 1
                    print(f"{image_count}")
                if(k == ord('q') or k == ord('Q')):
                    print(f"save to {save_root}")
                    break
            else:
                print("Error: ", grabResult.ErrorCode,
                      grabResult.ErrorDescription)
            grabResult.Release()
    except genicam.GenericException as e:
        print("An exception occurred.")
        print(e)
        exitCode = 1
    sys.exit(exitCode)
