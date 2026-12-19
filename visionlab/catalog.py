"""Finite vocabularies for COCO, CLIP and the planning boundary."""

from __future__ import annotations

LABELS = (
    "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|"
    "fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|"
    "elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|"
    "skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|"
    "tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|"
    "orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|bed|"
    "dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|oven|"
    "toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush"
).split("|")
ZH = (
    "人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 交通灯 消防栓 停车标志 停车计时器 长椅 "
    "鸟 猫 狗 马 羊 牛 大象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 滑雪板 单板滑雪板 "
    "球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 高脚杯 杯子 餐叉 餐刀 勺子 碗 香蕉 苹果 "
    "三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 餐桌 马桶 电视 笔记本电脑 鼠标 "
    "遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书本 时钟 花瓶 剪刀 玩具熊 吹风机 牙刷"
).split()
NAMES = dict(zip(LABELS, ZH, strict=True))

# Each tuple supplies a textual CLIP prompt and a short, displayable interpretation.
FINE: dict[str, dict[str, str]] = {
    "cup": {
        "ceramic coffee mug": "陶瓷马克杯",
        "paper takeaway cup": "外带纸杯",
        "glass tumbler": "玻璃杯",
        "teacup with saucer": "带托茶杯",
    },
    "bottle": {
        "plastic water bottle": "塑料水瓶",
        "metal insulated bottle": "金属保温瓶",
        "glass bottle": "玻璃瓶",
        "pump dispenser bottle": "按压瓶",
    },
    "bowl": {"salad bowl": "沙拉碗", "soup bowl": "汤碗", "empty ceramic bowl": "空瓷碗"},
    "book": {
        "hardcover book": "精装书",
        "spiral notebook": "线圈笔记本",
        "open book": "翻开的书",
        "paperback book": "平装书",
    },
    "laptop": {"open laptop computer": "打开的笔记本电脑", "closed laptop computer": "合上的笔记本电脑"},
    "cell phone": {
        "smartphone with black screen": "黑屏手机",
        "smartphone with a lit screen": "亮屏手机",
        "back of a smartphone": "手机背面",
        "keypad phone": "按键手机",
    },
    "mouse": {"wireless computer mouse": "无线鼠标", "wired computer mouse": "有线鼠标"},
    "keyboard": {"mechanical computer keyboard": "机械键盘", "slim computer keyboard": "薄型键盘"},
    "backpack": {"hiking backpack": "登山包", "school backpack": "双肩书包", "laptop backpack": "电脑背包"},
    "chair": {"office swivel chair": "办公转椅", "wooden chair": "木椅", "folding chair": "折叠椅"},
    "potted plant": {
        "potted succulent": "多肉盆栽",
        "leafy houseplant": "绿叶盆栽",
        "potted flowers": "盆花",
    },
    "car": {
        "sedan car": "轿车",
        "SUV car": "运动型多用途车",
        "taxi cab": "出租车",
        "hatchback car": "掀背车",
    },
    "bus": {"city transit bus": "城市公交", "coach bus": "长途客车", "school bus": "校车"},
    "truck": {"pickup truck": "皮卡", "delivery truck": "货车", "dump truck": "自卸卡车"},
    "sports ball": {"soccer ball": "足球", "basketball": "篮球", "tennis ball": "网球", "baseball": "棒球"},
    "handbag": {"canvas tote bag": "帆布袋", "leather purse": "皮包", "shoulder bag": "单肩包"},
    "clock": {"analog wall clock": "挂钟", "digital clock": "电子钟", "alarm clock": "闹钟"},
    "scissors": {"kitchen scissors": "厨房剪", "office scissors": "办公剪刀"},
    "vase": {"ceramic vase": "陶瓷花瓶", "clear glass vase": "透明玻璃花瓶"},
    "pizza": {"slice of pizza": "披萨切片", "whole round pizza": "圆形披萨"},
    "tv": {"flat screen television": "平板电视", "computer monitor": "电脑显示器"},
}
# Use unambiguous names for visually ambiguous COCO categories.
PROMPTS = {
    "mouse": "computer mouse",
    "remote": "remote control",
    "keyboard": "computer keyboard",
    "orange": "orange fruit",
    "tv": "television or monitor",
    "tie": "necktie",
    "person": "person",
}
TERMS: dict[str, tuple[str, ...]] = {
    "bottle": ("矿泉水", "纯净水", "饮用水", "water", "bottle", "shampoo"),
    "cup": ("咖啡", "coffee", "latte", "tea", "mug"),
    "book": ("笔记本", "图书", "笔记", "notebook", "journal", "isbn", "book"),
    "laptop": ("macbookair", "macbookpro", "macbook", "thinkpad", "laptop", "ideapad"),
    "cell phone": ("iphone", "smartphone", "手机"),
    "keyboard": ("keyboard", "键盘"),
    "mouse": ("mouse", "鼠标"),
    "bus": ("bus", "公交"),
    "stop sign": ("stop",),
    "car": ("taxi", "出租车"),
    "scissors": ("scissors", "剪刀"),
    "backpack": ("背包", "backpack"),
    "toothbrush": ("牙刷", "toothbrush"),
    "pizza": ("pizza", "披萨"),
    "cake": ("蛋糕", "cake"),
    "umbrella": ("umbrella", "雨伞"),
}

# Each policy is (group, permissible storage locations, action).
POLICIES: dict[str, tuple[str, tuple[str, ...], str]] = {}


def _register(labels: str, group: str, zones: str, hint: str) -> None:
    for label in labels.split("|"):
        POLICIES[label] = group, tuple(zones.split()), hint


_register(
    "laptop|mouse|keyboard|cell phone|remote",
    "数码设备",
    "work drawer",
    "常用设备集中放置，与水杯保持距离。",
)
_register("book", "书籍文具", "shelf work", "按使用频率排列，书脊朝外，留出取放空间。")
_register("scissors|knife", "工具", "tools", "收好刃口，单独放入有分隔的工具盒。")
_register("cup|bottle|wine glass", "饮水用品", "drink cupboard", "使用时放稳，收起前保持干燥。")
_register("bowl|fork|spoon", "餐具", "cupboard drawer", "清洁晾干后按用途分格收纳。")
_register("|".join(LABELS[46:56]), "食品", "food", "食品单独分区，按包装上的保存说明处理。")
_register(
    "backpack|handbag|suitcase|umbrella|tie",
    "随身用品",
    "entry shelf",
    "常用物品放在易取处，潮湿物品晾干后再收起。",
)
_register("|".join(LABELS[29:39]), "运动用品", "sport shelf", "同类配件集中放置，较重的物品放低层。")
_register("potted plant|vase", "绿植摆件", "decor", "放在稳固的位置，与电子设备分开。")
_register("hair drier|toothbrush", "个护用品", "care", "清洁后分类存放，电器远离水源。")
_register("teddy bear|clock", "生活用品", "shelf decor", "放在固定位置，取用后及时归位。")
ZONES = {
    "work": "桌面工作区",
    "drawer": "分隔抽屉",
    "shelf": "置物架",
    "tools": "工具盒",
    "drink": "饮水区",
    "cupboard": "餐具柜",
    "food": "食品区",
    "entry": "玄关区",
    "sport": "运动用品区",
    "decor": "展示区",
    "care": "洗护区",
    "stay": "保留原位",
}
SCENES = {
    "work": "办公学习",
    "dining": "用餐",
    "kitchen": "厨房",
    "traffic": "道路交通",
    "living": "居家",
    "sports": "运动",
    "unknown": "场景待确认",
}
ANCHORS = {
    "work": {"laptop", "mouse", "keyboard", "book"},
    "dining": set(LABELS[40:56]) | {"dining table"},
    "kitchen": set(LABELS[68:73]) | {"sink", "refrigerator"},
    "traffic": {"bus", "car", "motorcycle", "truck", "traffic light", "stop sign", "parking meter"},
    "living": {"bed", "couch", "tv", "potted plant", "vase", "teddy bear", "toilet"},
    "sports": set(LABELS[29:39]),
}


def policy(label: str) -> tuple[str, tuple[str, ...], str]:
    return POLICIES.get(label, ("场景要素", ("stay",), "仅记录，不参与物品收纳。"))
