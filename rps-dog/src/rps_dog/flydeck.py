"""How rps-dog appears in Flydeck."""

from flybrain_demo_api import DemoSpec

SPEC = DemoSpec(
    id="rps-dog",
    title="Rock paper scissors dog",
    summary="Show rock, paper or scissors to the camera; the dog answers. Fly brain vs neural net.",
    module="rps_dog.cli",
    needs=("Grove Vision AI V2 camera on USB", "Bittle X"),
    moves_robot=True,  # postures and a wave only, the legs do not walk
    supports_mock=True,
    transports=("mock", "usb", "ble"),
    guide="README.md",
    legs_move=lambda options: False,
    http_port=8797,
)
