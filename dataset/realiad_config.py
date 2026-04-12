# dataset_dir = "E:\\DeepLearning\\Datasets\\Real-IAD"

# dataset_config = {
#     "type": "explicit",
#
#     "image_reader": {
#         # "type": "opencv",
#         "type": "PIL",
#         "kwargs": {
#             "image_dir": f"{dataset_dir}/realiad_1024",
#             "color_mode": "RGB"
#         }
#     },
#
#     "train": {
#         "meta_file": [
#             f"{dataset_dir}/realiad_jsons_sv/audiojack.json",
#             f"{dataset_dir}/realiad_jsons_sv/bottle_cap.json",
#             f"{dataset_dir}/realiad_jsons_sv/button_battery.json",
#             f"{dataset_dir}/realiad_jsons_sv/end_cap.json",
#             f"{dataset_dir}/realiad_jsons_sv/eraser.json",
#             f"{dataset_dir}/realiad_jsons_sv/fire_hood.json",
#             f"{dataset_dir}/realiad_jsons_sv/mint.json",
#             f"{dataset_dir}/realiad_jsons_sv/mounts.json",
#             f"{dataset_dir}/realiad_jsons_sv/pcb.json",
#             f"{dataset_dir}/realiad_jsons_sv/phone_battery.json",
#             f"{dataset_dir}/realiad_jsons_sv/plastic_nut.json",
#             f"{dataset_dir}/realiad_jsons_sv/plastic_plug.json",
#             f"{dataset_dir}/realiad_jsons_sv/porcelain_doll.json",
#             f"{dataset_dir}/realiad_jsons_sv/regulator.json",
#             f"{dataset_dir}/realiad_jsons_sv/rolled_strip_base.json",
#             f"{dataset_dir}/realiad_jsons_sv/sim_card_set.json",
#             f"{dataset_dir}/realiad_jsons_sv/switch.json",
#             f"{dataset_dir}/realiad_jsons_sv/tape.json",
#             f"{dataset_dir}/realiad_jsons_sv/terminalblock.json",
#             f"{dataset_dir}/realiad_jsons_sv/toothbrush.json",
#             f"{dataset_dir}/realiad_jsons_sv/toy.json",
#             f"{dataset_dir}/realiad_jsons_sv/toy_brick.json",
#             f"{dataset_dir}/realiad_jsons_sv/transistor1.json",
#             f"{dataset_dir}/realiad_jsons_sv/u_block.json",
#             f"{dataset_dir}/realiad_jsons_sv/usb.json",
#             f"{dataset_dir}/realiad_jsons_sv/usb_adaptor.json",
#             f"{dataset_dir}/realiad_jsons_sv/vcpill.json",
#             f"{dataset_dir}/realiad_jsons_sv/wooden_beads.json",
#             f"{dataset_dir}/realiad_jsons_sv/woodstick.json",
#             f"{dataset_dir}/realiad_jsons_sv/zipper.json"
#         ],
#         "rebalance": False,
#         "hflip": False,
#         "vflip": False,
#         "rotate": False
#     },
#
#     "test": {
#         "meta_file": [
#             f"{dataset_dir}/realiad_jsons_sv/audiojack.json",
#             f"{dataset_dir}/realiad_jsons_sv/bottle_cap.json",
#             f"{dataset_dir}/realiad_jsons_sv/button_battery.json",
#             f"{dataset_dir}/realiad_jsons_sv/end_cap.json",
#             f"{dataset_dir}/realiad_jsons_sv/eraser.json",
#             f"{dataset_dir}/realiad_jsons_sv/fire_hood.json",
#             f"{dataset_dir}/realiad_jsons_sv/mint.json",
#             f"{dataset_dir}/realiad_jsons_sv/mounts.json",
#             f"{dataset_dir}/realiad_jsons_sv/pcb.json",
#             f"{dataset_dir}/realiad_jsons_sv/phone_battery.json",
#             f"{dataset_dir}/realiad_jsons_sv/plastic_nut.json",
#             f"{dataset_dir}/realiad_jsons_sv/plastic_plug.json",
#             f"{dataset_dir}/realiad_jsons_sv/porcelain_doll.json",
#             f"{dataset_dir}/realiad_jsons_sv/regulator.json",
#             f"{dataset_dir}/realiad_jsons_sv/rolled_strip_base.json",
#             f"{dataset_dir}/realiad_jsons_sv/sim_card_set.json",
#             f"{dataset_dir}/realiad_jsons_sv/switch.json",
#             f"{dataset_dir}/realiad_jsons_sv/tape.json",
#             f"{dataset_dir}/realiad_jsons_sv/terminalblock.json",
#             f"{dataset_dir}/realiad_jsons_sv/toothbrush.json",
#             f"{dataset_dir}/realiad_jsons_sv/toy.json",
#             f"{dataset_dir}/realiad_jsons_sv/toy_brick.json",
#             f"{dataset_dir}/realiad_jsons_sv/transistor1.json",
#             f"{dataset_dir}/realiad_jsons_sv/u_block.json",
#             f"{dataset_dir}/realiad_jsons_sv/usb.json",
#             f"{dataset_dir}/realiad_jsons_sv/usb_adaptor.json",
#             f"{dataset_dir}/realiad_jsons_sv/vcpill.json",
#             f"{dataset_dir}/realiad_jsons_sv/wooden_beads.json",
#             f"{dataset_dir}/realiad_jsons_sv/woodstick.json",
#             f"{dataset_dir}/realiad_jsons_sv/zipper.json"
#         ]
#     },
#
#     "pixel_mean": [0.485, 0.456, 0.406],
#     "pixel_std": [0.229, 0.224, 0.225]
# }

def get_dataset_config(dataset_dir):
    return {
        "type": "explicit",
        "image_reader": {
            "type": "PIL",
            "kwargs": {
                "image_dir": f"{dataset_dir}",
                "color_mode": "RGB"
            }
        },
        "train": {
            "meta_file": [
                f"{dataset_dir}/realiad_jsons_sv/audiojack.json",
                f"{dataset_dir}/realiad_jsons_sv/bottle_cap.json",
                f"{dataset_dir}/realiad_jsons_sv/button_battery.json",
                f"{dataset_dir}/realiad_jsons_sv/end_cap.json",
                f"{dataset_dir}/realiad_jsons_sv/eraser.json",
                f"{dataset_dir}/realiad_jsons_sv/fire_hood.json",
                f"{dataset_dir}/realiad_jsons_sv/mint.json",
                f"{dataset_dir}/realiad_jsons_sv/mounts.json",
                f"{dataset_dir}/realiad_jsons_sv/pcb.json",
                f"{dataset_dir}/realiad_jsons_sv/phone_battery.json",
                f"{dataset_dir}/realiad_jsons_sv/plastic_nut.json",
                f"{dataset_dir}/realiad_jsons_sv/plastic_plug.json",
                f"{dataset_dir}/realiad_jsons_sv/porcelain_doll.json",
                f"{dataset_dir}/realiad_jsons_sv/regulator.json",
                f"{dataset_dir}/realiad_jsons_sv/rolled_strip_base.json",
                f"{dataset_dir}/realiad_jsons_sv/sim_card_set.json",
                f"{dataset_dir}/realiad_jsons_sv/switch.json",
                f"{dataset_dir}/realiad_jsons_sv/tape.json",
                f"{dataset_dir}/realiad_jsons_sv/terminalblock.json",
                f"{dataset_dir}/realiad_jsons_sv/toothbrush.json",
                f"{dataset_dir}/realiad_jsons_sv/toy.json",
                f"{dataset_dir}/realiad_jsons_sv/toy_brick.json",
                f"{dataset_dir}/realiad_jsons_sv/transistor1.json",
                f"{dataset_dir}/realiad_jsons_sv/u_block.json",
                f"{dataset_dir}/realiad_jsons_sv/usb.json",
                f"{dataset_dir}/realiad_jsons_sv/usb_adaptor.json",
                f"{dataset_dir}/realiad_jsons_sv/vcpill.json",
                f"{dataset_dir}/realiad_jsons_sv/wooden_beads.json",
                f"{dataset_dir}/realiad_jsons_sv/woodstick.json",
                f"{dataset_dir}/realiad_jsons_sv/zipper.json"
            ],
            "rebalance": False,
            "hflip": False,
            "vflip": False,
            "rotate": False
        },
        "test": {
            "meta_file": [
                f"{dataset_dir}/realiad_jsons_sv/audiojack.json",
                f"{dataset_dir}/realiad_jsons_sv/bottle_cap.json",
                f"{dataset_dir}/realiad_jsons_sv/button_battery.json",
                f"{dataset_dir}/realiad_jsons_sv/end_cap.json",
                f"{dataset_dir}/realiad_jsons_sv/eraser.json",
                f"{dataset_dir}/realiad_jsons_sv/fire_hood.json",
                f"{dataset_dir}/realiad_jsons_sv/mint.json",
                f"{dataset_dir}/realiad_jsons_sv/mounts.json",
                f"{dataset_dir}/realiad_jsons_sv/pcb.json",
                f"{dataset_dir}/realiad_jsons_sv/phone_battery.json",
                f"{dataset_dir}/realiad_jsons_sv/plastic_nut.json",
                f"{dataset_dir}/realiad_jsons_sv/plastic_plug.json",
                f"{dataset_dir}/realiad_jsons_sv/porcelain_doll.json",
                f"{dataset_dir}/realiad_jsons_sv/regulator.json",
                f"{dataset_dir}/realiad_jsons_sv/rolled_strip_base.json",
                f"{dataset_dir}/realiad_jsons_sv/sim_card_set.json",
                f"{dataset_dir}/realiad_jsons_sv/switch.json",
                f"{dataset_dir}/realiad_jsons_sv/tape.json",
                f"{dataset_dir}/realiad_jsons_sv/terminalblock.json",
                f"{dataset_dir}/realiad_jsons_sv/toothbrush.json",
                f"{dataset_dir}/realiad_jsons_sv/toy.json",
                f"{dataset_dir}/realiad_jsons_sv/toy_brick.json",
                f"{dataset_dir}/realiad_jsons_sv/transistor1.json",
                f"{dataset_dir}/realiad_jsons_sv/u_block.json",
                f"{dataset_dir}/realiad_jsons_sv/usb.json",
                f"{dataset_dir}/realiad_jsons_sv/usb_adaptor.json",
                f"{dataset_dir}/realiad_jsons_sv/vcpill.json",
                f"{dataset_dir}/realiad_jsons_sv/wooden_beads.json",
                f"{dataset_dir}/realiad_jsons_sv/woodstick.json",
                f"{dataset_dir}/realiad_jsons_sv/zipper.json"
            ]
        },
        "pixel_mean": [0.485, 0.456, 0.406],
        "pixel_std": [0.229, 0.224, 0.225]
    }