from roboflow import Roboflow

rf = Roboflow(api_key="PzvehakfMVctMmPa5Fn1")
project = rf.workspace("cricket-ball-zgk1s").project("cricket-ball-qwzrd")
version = project.version(2)
dataset = version.download("yolov11")
                
