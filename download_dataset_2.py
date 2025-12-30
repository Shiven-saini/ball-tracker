from roboflow import Roboflow

rf = Roboflow(api_key="PzvehakfMVctMmPa5Fn1")           #IDC api key
project = rf.workspace("cars-zrbpe").project("cricket-5zb6z")
version = project.version(3)
dataset = version.download("yolov8")
