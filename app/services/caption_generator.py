"""AI 文案生成器 — DeepSeek API + 关键词匹配降级兜底

策略:
  Layer 1: DeepSeek Chat API (OpenAI 兼容协议)
  Layer 2: 关键词→预置文案 (离线兜底，永远可用)
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Optional

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)

# ============================================================
# 风格 → System Prompt 映射
# ============================================================

STYLE_DESCRIPTIONS: dict[str, str] = {
    "funny": "00后沙雕风格，精神状态美丽的发疯文学，用抽象话、谐音梗、网络热梗，要像真人随手发的朋友圈，不要太规整",
    "sarcastic": "阴阳怪气但不说脏话，高级内涵，表面夸实际损，用波浪号和emoji营造那种'你懂的'氛围",
    "cute": "软萌撒娇但不油腻，像小猫小狗的语气，适当用叠词、语气词（呀/嘛/啦），可爱但不刻意",
    "motivational": "松弛感励志，不要爹味说教，像闺蜜/兄弟给你打气，可以自嘲式鼓励，小红书氛围感但接地气",
    "romantic": "crush心动文学，甜而不腻，像暧昧期的小纸条，可以是暗恋、告白、或恋爱日常，要有氛围感",
}

SYSTEM_PROMPT_TEMPLATE = """你是一个面向18-25岁年轻人的表情包文案生成器，你的用户活跃在抖音、小红书、微博。

用户会告诉你 ta 现在的心情或想表达的内容。
请你生成 {count} 条适合做成表情包的短文案。

规则：
1. 每条 6-22 个字，适合做成表情包，太长放不下
2. 风格必须是「{style_desc}」
3. emoji 最多1个/条，位置自然不突兀
4. 优先使用当下流行语、谐音梗、发疯文学、抽象话
5. 要像真人随手发的，不要太工整、不要太像AI写的
6. 不要加引号、不要编号，只输出纯文案
7. 每条之间用换行分隔

输出格式：每行一条文案，不要有其他文字。"""


# ============================================================
# 关键词兜底词库
# ============================================================

FALLBACK_PATTERNS: dict[str, list[str]] = {
    # ---- 情绪/状态 ----
    "累": [
        "精神状态：已崩 😫",
        "累得想把自己挂闲鱼卖了",
        "今天的电量：1%，请及时充电",
        "身体在工位，灵魂已出窍",
        "别问我为什么瘫着，问就是没电了",
    ],
    "困": [
        "困到想把自己折叠起来 🥱",
        "眼睛：我想开 脑子：不你不想",
        "早上多睡5分钟，快乐一整天",
        "我的清醒程度：加载中 1%...",
        "生命不息，犯困不止",
    ],
    "开心": [
        "今天的快乐是XX给的 ✨",
        "嘴角疯狂上扬，按都按不住",
        "精神状态：极度美丽",
        "哈哈哈笑出鹅叫我本人",
        "今日份快乐已签收 📦",
    ],
    "难过": [
        "心里下了一场暴雨 🌧️",
        "没事，我只是需要重启一下",
        "成年人的崩溃只需一瞬间",
        "表面上：没事 内心里：已碎",
    ],
    "emo": [
        "深夜emo时间到 🕐",
        "网易云十级用户在此",
        "emo是今晚的底色",
        "耳机里的世界才是真实的",
        "一到晚上就自动切换emo模式",
    ],
    "无聊": [
        "无聊到开始数自己的头发",
        "有没有人出来玩！约饭搭子！",
        "闲到长蘑菇 🍄",
        "精神状态：已进入待机模式",
    ],

    # ---- 工作/学习 ----
    "周一": [
        "周一：我的怨气比鬼还重 😤",
        "周一的闹钟是世界上最大的恶意",
        "周末你走慢点，我还没准备好面对周一",
        "周一的状态：已死机，请稍后再试",
    ],
    "周五": [
        "周五不摸鱼，人生路白走 🐟",
        "周五下午5点后的我，人格切换中",
        "灵魂已提前进入周末模式",
        "摸到就是赚到，周五不积极思想有问题",
        "距离周末还有：最后几小时冲刺",
    ],
    "上班": [
        "上班哪有不疯的，硬撑罢了",
        "我去上班了（指去摸鱼了）",
        "这份工作给我带来了什么？工资。还有呢？没有了。",
        "讨厌上班，但喜欢发工资那天 💰",
        "工位是我的第二个被窝",
        "上班发疯文学十级学者",
        "精神状态：上班前美丽，上班后破碎",
    ],
    "加班": [
        "加不完的班，续不完的命 ☕",
        "别人在蹦迪，我在加班写bug",
        "加班费？那是什么，能吃吗",
        "这个点还在加班，我是大冤种",
    ],
    "不想上班": [
        "每天早上都在后悔为什么没有当富二代",
        "不想上班的第10086天",
        "如果我突然暴富了，第一个通知公司",
        "上班就像一场看不到头的马拉松 🏃",
        "想过一种不上班但有钱的生活",
    ],
    "发工资": [
        "工资到账的那一刻，又可以了 💸",
        "发了工资=又可以活到下个月",
        "工资：来了 花呗：拿来吧你",
        "发工资第一天：有钱人 发工资第七天：要饭的",
    ],
    "考试": [
        "考试前：我一定行 考试后：我是谁我在哪",
        "复习了但没完全复习 📚",
        "临时抱佛脚冠军选手",
        "不求高分，只求及格，拜托了",
    ],
    "毕业": [
        "终于毕业了！但接下来怎么办... 🎓",
        "毕业=从学生到打工人的物种进化",
        "再见了我的学生时代",
        "毕业快乐（但内心慌得一批）",
    ],

    # ---- 钱/消费 ----
    "穷": [
        "银行卡余额：-999（四舍五入）💸",
        "穷得只剩下一身正气",
        "这个月又白干了",
        "我的钱去哪了？我也想知道",
        "不是不消费，是真的消费不起",
        "是贫穷让我学会了克制（并没有）",
    ],
    "没钱": [
        "看到价格的那一刻，我突然不爱了",
        "穷是我的出厂设置",
        "钱不是问题，问题是我没钱",
        "购物车里的东西比我命都长 🛒",
    ],
    "花钱": [
        "花钱一时爽，月底火葬场",
        "冲动消费是我最大的运动量",
        "钱是王八蛋，花完再赚",
        "买之前：我需要 买之后：我后悔 🔥",
    ],
    "省钱": [
        "今天是省钱挑战的第0天（已失败）",
        "省什么省，开心最重要",
    ],

    # ---- 社交/感情 ----
    "单身": [
        "单身使我自由，但也使我的饭搭子为零 🕊️",
        "别人在约会，我在峡谷里大杀四方",
        "不谈恋爱，屁事没有",
        "单身久了看狗都觉得眉清目秀",
        "我单身我骄傲（其实也没有很骄傲）",
    ],
    "恋爱": [
        "建议把谈恋爱纳入医保，治不好我 💔",
        "又是为别人爱情流泪的纯爱战士 🍋",
        "你们谈吧，我在旁边嗑就行",
        "甜甜的恋爱什么时候轮到我啊",
        "纯爱战士应声倒地",
    ],
    "crush": [
        "crush来了，恋爱脑启动了 💘",
        "今天的crush回我消息了！开心到螺旋升天",
        "看到crush的那一刻，脑子就不会转了",
        "crush：普通行为 我：他是不是喜欢我",
    ],
    "暧昧": [
        "在吗？这两个字的杀伤力谁懂",
        "暧昧让人受尽委屈（但我还是选择了暧昧）",
        "想发消息但不想太主动，谁懂",
        "正在经历一段没有名分的甜蜜 💭",
    ],
    "分手": [
        "分手后：时间会治愈一切（正在倒计时中）",
        "拜拜就拜拜，下一个更乖",
        "删除聊天记录，清理脑内缓存",
        "我很好（真的吗）",
    ],
    "朋友": [
        "朋友就是那个看了你八百个缺点还不跑的人",
        "遇到懂你的饭搭子就珍惜吧 🍲",
        "真正的朋友：帮你骂人、陪你吃饭、给你转钱",
    ],
    "社恐": [
        "i人社交续航：2小时，然后关机 🔋",
        "表面上在听，实际上在想什么时候能回家",
        "社交场合的我：请勿打扰模式",
        "不是高冷，是真的不知道说什么",
    ],

    # ---- 外貌/形象 ----
    "帅": [
        "这张脸是女娲的毕业设计 😎",
        "帅到没朋友（也没对象）",
        "今天的颜值也在线营业中",
        "帅是一种人生态度",
    ],
    "美": [
        "今天也是被自己美到的一天 ✨",
        "这颜值建议直接上保险",
        "素颜抗打，化妆起飞",
        "美貌是第一生产力",
    ],
    "丑": [
        "今天这个丑我先出了",
        "无所谓，我会戴上口罩 😷",
        "长成这样，也是一种天赋",
    ],
    "胖": [
        "我不是胖，是可爱在膨胀 🎈",
        "瘦过，但那都是很久以前的事了",
        "减肥是明天的事，今天先吃",
        "体重是个谜，不要试图解开它",
    ],
    "减肥": [
        "明天开始减肥（这句话说了三年）🏃",
        "吃完这顿就减肥，我说真的",
        "减肥第一天：放弃",
        "运动五分钟，奖励自己一顿大餐",
        "我和减肥之间，隔着一个外卖的距离",
    ],
    "自拍": [
        "今天的自拍，请查收 📸",
        "几百张照片就选出一张，容易吗我",
        "美颜相机，我的本命APP",
        "P图是一项生存技能",
    ],

    # ---- 吃/喝 ----
    "吃": [
        "没有什么是一顿火锅解决不了的 🍲",
        "人生的意义就是吃好吃的",
        "今天也是认真干饭的一天",
        "吃饭是第一生产力",
        "看到美食的那一刻，烦恼消失",
    ],
    "饿": [
        "饿到能吃下一头牛（这是保守估计）🐂",
        "再不吃饭我的肚子就要起义了",
        "现在是北京时间：该吃饭了",
        "饥饿让我面目全非",
    ],
    "奶茶": [
        "奶茶是液体，不算热量 🧋",
        "没有奶茶的下午是不完整的",
        "少糖去冰，已经是我最后的倔强",
        "秋天的第一杯奶茶，冬天的第N杯",
        "奶茶续命中，请勿打扰",
    ],

    # ---- 天气/季节 ----
    "下雨": [
        "下雨天最适合做的事：躺着 🌧️",
        "天空在哭，我也在emo",
        "下雨天出门？不可能的",
        "今天适合在家当个废物",
    ],
    "热": [
        "热到融化，建议直接把我放冰箱 🫠",
        "我和烤肉的距离只差一把孜然",
        "出门5分钟，流汗2小时",
        "这条命是空调给的",
    ],
    "冷": [
        "冷到不想出被窝，被窝就是我的结界 🥶",
        "冬天最适合的活动：冬眠",
        "我的手脚已经不是我的了",
        "穿得像个粽子，还是冷",
    ],
    "夏天": [
        "夏天的命是空调和冰西瓜给的 🍉",
        "夏天=防晒霜+遮阳伞+不出门",
        "夏天只有一个愿望：别出汗",
    ],
    "冬天": [
        "冬天起床需要动用全部的意志力 ❄️",
        "被窝，人类最好的发明",
        "冬天长胖是对季节基本的尊重",
    ],

    # ---- 生活日常 ----
    "熬夜": [
        "熬夜冠军非我莫属 🏆",
        "熬夜一时爽，明早起不来",
        "再说一遍：今晚一定早睡（骗自己）",
        "深夜的手机特别好玩，谁懂",
        "熬夜是一种人生态度（不推荐）",
    ],
    "躺平": [
        "今日状态：已躺平 🛏️",
        "躺平不丢人，舒服最重要",
        "我的人生信条：能躺着绝对不坐着",
        "卷不动了，告辞",
    ],
    "摆烂": [
        "摆烂是一种人生态度 🤷",
        "今天也在认真地摆烂",
        "逃避虽然可耻但有用",
        "无所谓，我会出手（摆烂版）",
    ],
    "内卷": [
        "别卷了，再卷我就躺下了",
        "卷王请收下我的膝盖",
        "你们卷吧，我退出",
    ],
    "周末": [
        "周末=充电模式 🔋",
        "周末的快乐，打工人最懂",
        "周末请对我好一点",
        "周末安排：吃饭、睡觉、不接电话",
    ],
    "假期": [
        "假期余额不足，请及时行乐 🏖️",
        "假期过得太快就像龙卷风",
        "已经开始想念假期了",
        "假期已经把我惯坏了",
    ],
    "睡觉": [
        "睡觉是全世界最幸福的事，没有之一 😴",
        "我和我的床，命中注定",
        "早起是不可能的，这辈子都不可能的",
    ],
    "健身": [
        "办了卡就是练了 💪",
        "健身就是为了更好地吃",
        "今天去了健身房（指在门口路过）",
        "健身搭子在哪里！",
    ],
    "游戏": [
        "上号！这一把我必C 🎮",
        "游戏五分钟，生气俩小时",
        "队友：你怎么又死了 我：这是一个哲学问题",
        "玩游戏吗？输了也开心的那种",
    ],

    # ---- 抽象/万能 ----
    "好难": [
        "这个题超纲了兄弟",
        "学会了但没完全学会",
        "我的cpu要烧了 🔥",
    ],
    "无语": [
        "一时之间竟不知从何说起",
        "我的沉默震耳欲聋",
        "不知道该说什么，先吃口瓜 🍉",
    ],
    "离谱": [
        "离了大谱",
        "这个世界终于疯了 🌍",
        "这很难评，祝他成功吧",
    ],
}

# 编译关键词正则（按长度降序，优先匹配长词）
_FALLBACK_KEYS = sorted(FALLBACK_PATTERNS.keys(), key=len, reverse=True)
_FALLBACK_REGEX = re.compile("|".join(re.escape(k) for k in _FALLBACK_KEYS))


# ============================================================
# 文案生成器
# ============================================================

class CaptionGenerator:
    """AI 文案生成服务"""

    def __init__(self):
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(15.0))
        return self._client

    async def generate(
        self,
        prompt: str,
        style: str = "funny",
        count: int = 3,
    ) -> dict:
        """生成候选文案

        Args:
            prompt: 用户描述的心情/场景
            style: 文案风格
            count: 返回条数

        Returns:
            {"captions": [...], "source": "ai"|"fallback", "prompt_used": str, "generated_at": str}
        """
        settings = get_settings()
        provider = settings.llm_provider
        style_desc = STYLE_DESCRIPTIONS.get(style, STYLE_DESCRIPTIONS["funny"])
        model = settings.llm_model
        base_url = settings.deepseek_base_url

        # ---- Layer 1: DeepSeek API ----
        if provider == "deepseek" and settings.deepseek_api_key:
            try:
                captions = await self._call_deepseek(
                    prompt, style_desc, count,
                    settings.deepseek_api_key, base_url, model,
                )
                return self._build_response(captions, style, "ai")
            except Exception as e:
                logger.warning(f"DeepSeek API failed, using fallback: {e}")

        # ---- Layer 2: 关键词匹配 ----
        logger.info(f"Using keyword fallback for prompt: {prompt[:50]}")
        captions = self._keyword_match(prompt, style, count)
        return self._build_response(captions, style, "fallback")

    # ---- DeepSeek API 调用 (OpenAI 兼容协议) ----

    async def _call_deepseek(
        self, prompt: str, style_desc: str, count: int,
        api_key: str, base_url: str, model: str,
    ) -> list[str]:
        """调用 DeepSeek Chat API (兼容 OpenAI Chat Completions 协议)"""
        client = await self._get_client()
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(count=count, style_desc=style_desc)

        resp = await client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": 300,
                "temperature": 0.9,
            },
        )
        resp.raise_for_status()
        data = resp.json()

        text = data["choices"][0]["message"]["content"].strip()
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        logger.info(f"DeepSeek generated {len(lines)} captions (model={model})")
        return lines[:count]

    # ---- 关键词匹配 ----

    def _keyword_match(self, prompt: str, style: str, count: int) -> list[str]:
        """根据关键词从内置词库匹配文案"""
        from random import shuffle

        results: list[str] = []
        seen: set[str] = set()

        # 找到所有匹配的关键词
        for match in _FALLBACK_REGEX.finditer(prompt):
            key = match.group()
            candidates = FALLBACK_PATTERNS.get(key, [])
            for c in candidates:
                if c not in seen:
                    results.append(c)
                    seen.add(c)

        # 如果没有直接匹配，做模糊匹配（包含子串）
        if not results:
            for key in _FALLBACK_KEYS:
                if key in prompt:
                    candidates = FALLBACK_PATTERNS.get(key, [])
                    for c in candidates:
                        if c not in seen:
                            results.append(c)
                            seen.add(c)

        # 实在太冷门，返回通用年轻人沙雕文案
        if not results:
            results = [
                "这很难评，祝我成功吧 😅",
                "精神状态：美丽但发疯",
                "无所谓，反正我会出手",
                "家人们谁懂啊",
                "主打一个心态好",
                "可以，但没必要",
                "懂了，但没完全懂",
                "今天是来人间凑数的一天",
                "主打一个活出自我",
                "不管了先开心再说",
            ]

        shuffle(results)
        return results[:count]

    # ---- 响应构建 ----

    @staticmethod
    def _build_response(captions: list[str], style: str, source: str) -> dict:
        source_label = "ai_generated" if source == "ai" else "keyword_fallback"
        return {
            "captions": [
                {"text": c, "style": style, "source": source_label, "length": len(c)}
                for c in captions
            ],
            "prompt_used": "",  # 由调用者填充
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None


# ---- 全局单例 ----

_generator: Optional[CaptionGenerator] = None


def get_caption_generator() -> CaptionGenerator:
    global _generator
    if _generator is None:
        _generator = CaptionGenerator()
    return _generator
