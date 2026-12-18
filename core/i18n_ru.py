import re
import unicodedata

# =====================================================================
# TrueLine Stats v3.9 — Полный модуль русской локализации (0 токенов)
# Покрывает: клубы мира, лиги, страны, комментарии матча, события/инциденты,
# позиции, тактику тренеров, травмы, трансферы, зоны таблицы, погоду и UI.
# =====================================================================

_CYR_RE = re.compile(r"[а-яёА-ЯЁ]")
_LAT_RE = re.compile(r"[a-zA-Z]")


def is_cyrillic(text: str | None) -> bool:
    return bool(_CYR_RE.search(text or ""))


def _strip_accents(text: str) -> str:
    special = {
        "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D",
        "ß": "ss", "æ": "ae", "Æ": "Ae", "œ": "oe", "Œ": "Oe", "ı": "i", "İ": "I",
        "ş": "sh", "Ş": "Sh", "ğ": "g", "Ğ": "G", "ç": "ch", "Ç": "Ch",
    }
    out = "".join(special.get(ch, ch) for ch in (text or ""))
    nfkd = unicodedata.normalize("NFKD", out)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _norm_key(text: str) -> str:
    s = _strip_accents(text or "").lower()
    s = re.sub(r"[^a-z0-9\s\-&]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------
# 1. СТРАНЫ И КОДЫ ISO
# ---------------------------------------------------------------------
COUNTRIES_RU: dict[str, str] = {
    "england": "Англия", "eng": "Англия", "united kingdom": "Великобритания", "uk": "Великобритания", "gb": "Великобритания",
    "scotland": "Шотландия", "sco": "Шотландия", "wales": "Уэльс", "wal": "Уэльс",
    "northern ireland": "Северная Ирландия", "nir": "Северная Ирландия", "ireland": "Ирландия", "irl": "Ирландия", "ie": "Ирландия",
    "spain": "Испания", "esp": "Испания", "es": "Испания",
    "italy": "Италия", "ita": "Италия", "it": "Италия",
    "germany": "Германия", "ger": "Германия", "deu": "Германия", "de": "Германия",
    "france": "Франция", "fra": "Франция", "fr": "Франция",
    "netherlands": "Нидерланды", "holland": "Нидерланды", "ned": "Нидерланды", "nl": "Нидерланды",
    "portugal": "Португалия", "por": "Португалия", "pt": "Португалия",
    "belgium": "Бельгия", "bel": "Бельгия", "be": "Бельгия",
    "russia": "Россия", "rus": "Россия", "ru": "Россия", "russian federation": "Россия",
    "turkey": "Турция", "turkiye": "Турция", "tur": "Турция", "tr": "Турция",
    "greece": "Греция", "gre": "Греция", "gr": "Греция",
    "austria": "Австрия", "aut": "Австрия", "at": "Австрия",
    "switzerland": "Швейцария", "sui": "Швейцария", "swz": "Швейцария", "ch": "Швейцария",
    "poland": "Польша", "pol": "Польша", "pl": "Польша",
    "czechia": "Чехия", "czech republic": "Чехия", "cze": "Чехия", "cz": "Чехия",
    "slovakia": "Словакия", "svk": "Словакия", "sk": "Словакия",
    "denmark": "Дания", "den": "Дания", "dnk": "Дания", "dk": "Дания",
    "sweden": "Швеция", "swe": "Швеция", "se": "Швеция",
    "norway": "Норвегия", "nor": "Норвегия", "no": "Норвегия",
    "finland": "Финляндия", "fin": "Финляндия", "fi": "Финляндия",
    "iceland": "Исландия", "isl": "Исландия",
    "croatia": "Хорватия", "cro": "Хорватия", "hr": "Хорватия",
    "serbia": "Сербия", "srb": "Сербия", "rs": "Сербия",
    "slovenia": "Словения", "svn": "Словения", "si": "Словения",
    "bosnia and herzegovina": "Босния и Герцеговина", "bosnia": "Босния и Герцеговина", "bih": "Босния и Герцеговина",
    "montenegro": "Черногория", "mne": "Черногория",
    "north macedonia": "Северная Македония", "mkd": "Северная Македония",
    "albania": "Албания", "alb": "Албания",
    "ukraine": "Украина", "ukr": "Украина", "ua": "Украина",
    "belarus": "Беларусь", "blr": "Беларусь", "by": "Беларусь",
    "romania": "Румыния", "rou": "Румыния", "ro": "Румыния",
    "hungary": "Венгрия", "hun": "Венгрия", "hu": "Венгрия",
    "bulgaria": "Болгария", "bul": "Болгария", "bg": "Болгария",
    "cyprus": "Кипр", "cyp": "Кипр",
    "israel": "Израиль", "isr": "Израиль",
    "kazakhstan": "Казахстан", "kaz": "Казахстан", "kz": "Казахстан",
    "georgia": "Грузия", "geo": "Грузия", "ge": "Грузия",
    "armenia": "Армения", "arm": "Армения", "am": "Армения",
    "azerbaijan": "Азербайджан", "aze": "Азербайджан", "az": "Азербайджан",
    "uzbekistan": "Узбекистан", "uzb": "Узбекистан", "uz": "Узбекистан",
    "moldova": "Молдова", "mda": "Молдова",
    "lithuania": "Литва", "latvia": "Латвия", "estonia": "Эстония",
    "brazil": "Бразилия", "bra": "Бразилия", "br": "Бразилия",
    "argentina": "Аргентина", "arg": "Аргентина", "ar": "Аргентина",
    "colombia": "Колумбия", "col": "Колумбия", "co": "Колумбия",
    "chile": "Чили", "chi": "Чили", "cl": "Чили",
    "uruguay": "Уругвай", "uru": "Уругвай", "uy": "Уругвай",
    "paraguay": "Парагвай", "par": "Парагвай",
    "ecuador": "Эквадор", "ecu": "Эквадор",
    "peru": "Перу", "per": "Перу",
    "venezuela": "Венесуэла", "bolivia": "Боливия",
    "mexico": "Мексика", "mex": "Мексика", "mx": "Мексика",
    "usa": "США", "united states": "США", "us": "США",
    "canada": "Канада", "can": "Канада", "ca": "Канада",
    "costa rica": "Коста-Рика", "panama": "Панама", "jamaica": "Ямайка",
    "japan": "Япония", "jpn": "Япония", "jp": "Япония",
    "south korea": "Южная Корея", "korea republic": "Южная Корея", "kor": "Южная Корея", "kr": "Южная Корея",
    "china": "Китай", "chn": "Китай", "cn": "Китай",
    "australia": "Австралия", "aus": "Австралия", "au": "Австралия",
    "new zealand": "Новая Зеландия", "nzl": "Новая Зеландия",
    "saudi arabia": "Саудовская Аравия", "ksa": "Саудовская Аравия", "sa": "Саудовская Аравия",
    "uae": "ОАЭ", "united arab emirates": "ОАЭ",
    "qatar": "Катар", "qat": "Катар",
    "iran": "Иран", "iraq": "Ирак", "jordan": "Иордания", "kuwait": "Кувейт", "bahrain": "Бахрейн",
    "india": "Индия", "thailand": "Таиланд", "indonesia": "Индонезия", "vietnam": "Вьетнам", "malaysia": "Малайзия", "singapore": "Сингапур",
    "egypt": "Египет", "egy": "Египет",
    "morocco": "Марокко", "mar": "Марокко",
    "algeria": "Алжир", "alg": "Алжир",
    "tunisia": "Тунис", "tun": "Тунис",
    "nigeria": "Нигерия", "nga": "Нигерия",
    "senegal": "Сенегал", "sen": "Сенегал",
    "ghana": "Гана", "gha": "Гана",
    "cameroon": "Камерун", "cmr": "Камерун",
    "ivory coast": "Кот-д’Ивуар", "cote d ivoire": "Кот-д’Ивуар", "civ": "Кот-д’Ивуар",
    "south africa": "ЮАР", "rsa": "ЮАР", "mali": "Мали", "guinea": "Гвинея", "dr congo": "ДР Конго", "congo": "Конго",
    "world": "Мир", "europe": "Европа", "international": "Международные", "south america": "Южная Америка",
    "africa": "Африка", "asia": "Азия", "north america": "Северная Америка", "concacaf": "КОНКАКАФ", "uefa": "УЕФА", "fifa": "ФИФА",
}

# ---------------------------------------------------------------------
# 2. ЛИГИ И ТУРНИРЫ
# ---------------------------------------------------------------------
LEAGUES_RU: dict[str, str] = {
    "premier league": "Премьер-лига",
    "english premier league": "АПЛ (Премьер-лига)",
    "championship": "Чемпионшип",
    "efl championship": "Чемпионшип",
    "league one": "Первая лига Англии",
    "league two": "Вторая лига Англии",
    "national league": "Национальная лига",
    "fa cup": "Кубок Англии",
    "efl cup": "Кубок английской лиги",
    "carabao cup": "Кубок английской лиги",
    "community shield": "Суперкубок Англии",
    "la liga": "Ла Лига",
    "laliga": "Ла Лига",
    "laliga ea sports": "Ла Лига",
    "laliga 2": "Сегунда",
    "laliga hypermotion": "Сегунда",
    "segunda division": "Сегунда",
    "copa del rey": "Кубок Испании",
    "supercopa de espana": "Суперкубок Испании",
    "serie a": "Серия А",
    "serie b": "Серия Б",
    "serie c": "Серия С",
    "coppa italia": "Кубок Италии",
    "supercoppa italiana": "Суперкубок Италии",
    "bundesliga": "Бундеслига",
    "2. bundesliga": "2-я Бундеслига",
    "2 bundesliga": "2-я Бундеслига",
    "3. liga": "3-я лига Германии",
    "dfb pokal": "Кубок Германии",
    "dfb-pokal": "Кубок Германии",
    "ligue 1": "Лига 1",
    "ligue 2": "Лига 2",
    "coupe de france": "Кубок Франции",
    "national": "Насьональ",
    "eredivisie": "Эредивизи",
    "eerste divisie": "Эрстедивизи",
    "knvb beker": "Кубок Нидерландов",
    "liga portugal": "Примейра-лига",
    "liga portugal betclic": "Примейра-лига",
    "primeira liga": "Примейра-лига",
    "liga portugal 2": "Вторая лига Португалии",
    "taca de portugal": "Кубок Португалии",
    "uefa champions league": "Лига чемпионов УЕФА",
    "champions league": "Лига чемпионов УЕФА",
    "uefa europa league": "Лига Европы УЕФА",
    "europa league": "Лига Европы УЕФА",
    "uefa conference league": "Лига конференций УЕФА",
    "uefa europa conference league": "Лига конференций УЕФА",
    "conference league": "Лига конференций УЕФА",
    "uefa nations league": "Лига наций УЕФА",
    "uefa super cup": "Суперкубок УЕФА",
    "fifa world cup": "Чемпионат мира",
    "world cup": "Чемпионат мира",
    "euro": "Чемпионат Европы",
    "copa america": "Кубок Америки",
    "copa libertadores": "Кубок Либертадорес",
    "copa sudamericana": "Южноамериканский кубок",
    "africa cup of nations": "Кубок африканских наций",
    "asian cup": "Кубок Азии",
    "russian premier league": "РПЛ (Премьер-лига)",
    "fnl": "Первая лига (ФНЛ)",
    "russian cup": "Кубок России",
    "jupiler pro league": "Про-лига Бельгии",
    "pro league": "Про-лига",
    "super lig": "Суперлига Турции",
    "trendyol super lig": "Суперлига Турции",
    "super league": "Суперлига",
    "super league 1": "Суперлига Греции",
    "premiership": "Премьершип",
    "scottish premiership": "Премьершип Шотландии",
    "ekstraklasa": "Экстракласа",
    "eliteserien": "Элитсериен",
    "allsvenskan": "Аллсвенскан",
    "superliga": "Суперлига",
    "veikkausliiga": "Вейккауслига",
    "mls": "МЛС",
    "major league soccer": "МЛС",
    "liga mx": "Лига МХ",
    "primera division": "Примера",
    "liga profesional": "Лига Професиональ",
    "brasileirao serie a": "Серия А Бразилии",
    "j1 league": "Джей-лига 1",
    "j2 league": "Джей-лига 2",
    "k league 1": "К-Лига 1",
    "saudi pro league": "Саудовская Про-лига",
    "a-league": "А-Лига",
    "club friendlies": "Товарищеские матчи",
    "international friendlies": "Товарищеские матчи сборных",
    "synthetic pro league": "Демо-лига (синтетика)",
}

# ---------------------------------------------------------------------
# 3. ФУТБОЛЬНЫЕ КЛУБЫ МИРА (400+ точных названий)
# ---------------------------------------------------------------------
TEAMS_RU: dict[str, str] = {
    # Англия
    "arsenal": "Арсенал", "arsenal fc": "Арсенал",
    "aston villa": "Астон Вилла",
    "bournemouth": "Борнмут", "afc bournemouth": "Борнмут",
    "brentford": "Брентфорд",
    "brighton": "Брайтон", "brighton & hove albion": "Брайтон", "brighton and hove albion": "Брайтон", "brighton hove albion": "Брайтон",
    "chelsea": "Челси", "chelsea fc": "Челси",
    "crystal palace": "Кристал Пэлас",
    "everton": "Эвертон",
    "fulham": "Фулхэм",
    "ipswich": "Ипсвич Таун", "ipswich town": "Ипсвич Таун",
    "leicester": "Лестер Сити", "leicester city": "Лестер Сити",
    "liverpool": "Ливерпуль", "liverpool fc": "Ливерпуль",
    "manchester city": "Манчестер Сити", "man city": "Манчестер Сити",
    "manchester united": "Манчестер Юнайтед", "man united": "Манчестер Юнайтед", "man utd": "Манчестер Юнайтед",
    "newcastle": "Ньюкасл Юнайтед", "newcastle united": "Ньюкасл Юнайтед",
    "nottingham forest": "Ноттингем Форест", "nott m forest": "Ноттингем Форест", "forest": "Ноттингем Форест",
    "southampton": "Саутгемптон",
    "tottenham": "Тоттенхэм", "tottenham hotspur": "Тоттенхэм", "spurs": "Тоттенхэм",
    "west ham": "Вест Хэм", "west ham united": "Вест Хэм",
    "wolverhampton": "Вулверхэмптон", "wolverhampton wanderers": "Вулверхэмптон", "wolves": "Вулверхэмптон",
    "leeds": "Лидс Юнайтед", "leeds united": "Лидс Юнайтед",
    "burnley": "Бёрнли",
    "sheffield united": "Шеффилд Юнайтед", "sheffield utd": "Шеффилд Юнайтед",
    "sheffield wednesday": "Шеффилд Уэнсдей",
    "sunderland": "Сандерленд",
    "middlesbrough": "Мидлсбро",
    "west brom": "Вест Бромвич", "west bromwich albion": "Вест Бромвич",
    "watford": "Уотфорд",
    "norwich": "Норвич Сити", "norwich city": "Норвич Сити",
    "coventry": "Ковентри Сити", "coventry city": "Ковентри Сити",
    "blackburn": "Блэкберн Роверс", "blackburn rovers": "Блэкберн Роверс",
    "millwall": "Миллуолл",
    "swansea": "Суонси Сити", "swansea city": "Суонси Сити",
    "bristol city": "Бристоль Сити",
    "stoke": "Сток Сити", "stoke city": "Сток Сити",
    "preston": "Престон", "preston north end": "Престон",
    "qpr": "КПР", "queens park rangers": "КПР",
    "derby": "Дерби Каунти", "derby county": "Дерби Каунти",
    "hull": "Халл Сити", "hull city": "Халл Сити",
    "portsmouth": "Портсмут",
    "plymouth": "Плимут Аргайл", "plymouth argyle": "Плимут Аргайл",
    "cardiff": "Кардифф Сити", "cardiff city": "Кардифф Сити",
    "luton": "Лутон Таун", "luton town": "Лутон Таун",
    "oxford united": "Оксфорд Юнайтед",
    "birmingham": "Бирмингем Сити", "birmingham city": "Бирмингем Сити",
    "wrexham": "Рексхэм",
    "bolton": "Болтон Уондерерс", "bolton wanderers": "Болтон Уондерерс",
    "charlton": "Чарльтон Атлетик", "charlton athletic": "Чарльтон Атлетик",
    "lincoln city": "Линкольн Сити",
    "huddersfield": "Хаддерсфилд", "huddersfield town": "Хаддерсфилд",
    "reading": "Рединг", "wigan athletic": "Уиган", "barnsley": "Барнсли", "blackpool": "Блэкпул",
    "peterborough united": "Питерборо", "rotherham united": "Ротерхэм", "wycombe wanderers": "Уиком",

    # Испания
    "real madrid": "Реал Мадрид",
    "barcelona": "Барселона", "fc barcelona": "Барселона",
    "atletico madrid": "Атлетико Мадрид", "atletico de madrid": "Атлетико Мадрид", "club atletico de madrid": "Атлетико Мадрид",
    "athletic bilbao": "Атлетик Бильбао", "athletic club": "Атлетик Бильбао",
    "real sociedad": "Реал Сосьедад",
    "villarreal": "Вильярреал", "villarreal cf": "Вильярреал",
    "real betis": "Бетис", "betis": "Бетис",
    "sevilla": "Севилья", "sevilla fc": "Севилья",
    "valencia": "Валенсия", "valencia cf": "Валенсия",
    "girona": "Жирона", "girona fc": "Жирона",
    "celta vigo": "Сельта", "celta de vigo": "Сельта", "rc celta": "Сельта", "celta": "Сельта",
    "osasuna": "Осасуна", "ca osasuna": "Осасуна",
    "mallorca": "Мальорка", "rcd mallorca": "Мальорка",
    "getafe": "Хетафе", "getafe cf": "Хетафе",
    "rayo vallecano": "Райо Вальекано",
    "espanyol": "Эспаньол", "rcd espanyol": "Эспаньол",
    "alaves": "Алавес", "deportivo alaves": "Алавес",
    "las palmas": "Лас-Пальмас", "ud las palmas": "Лас-Пальмас",
    "leganes": "Леганес", "cd leganes": "Леганес",
    "valladolid": "Вальядолид", "real valladolid": "Вальядолид",
    "levante": "Леванте", "elche": "Эльче", "real oviedo": "Овьедо",
    "real racing club": "Расинг Сантандер", "racing santander": "Расинг Сантандер",
    "granada": "Гранада", "almeria": "Альмерия", "real zaragoza": "Сарагоса",
    "sporting gijon": "Спортинг Хихон", "cadiz": "Кадис", "eibar": "Эйбар",
    "deportivo la coruna": "Депортиво", "malaga": "Малага", "tenerife": "Тенерифе",
    "huesca": "Уэска", "burgos": "Бургос", "mirandes": "Мирандес", "albacete": "Альбасете",

    # Италия
    "inter": "Интер", "inter milan": "Интер", "fc internazionale milano": "Интер", "internazionale": "Интер",
    "ac milan": "Милан", "milan": "Милан",
    "juventus": "Ювентус", "juventus fc": "Ювентус",
    "napoli": "Наполи", "ssc napoli": "Наполи",
    "atalanta": "Аталанта", "atalanta bc": "Аталанта",
    "as roma": "Рома", "roma": "Рома",
    "lazio": "Лацио", "ss lazio": "Лацио",
    "fiorentina": "Фиорентина", "acf fiorentina": "Фиорентина",
    "bologna": "Болонья", "bologna fc": "Болонья",
    "torino": "Торино", "torino fc": "Торино",
    "udinese": "Удинезе",
    "genoa": "Дженоа",
    "cagliari": "Кальяри",
    "parma": "Парма", "parma calcio": "Парма",
    "como": "Комо", "como 1907": "Комо",
    "hellas verona": "Верона", "verona": "Верона",
    "lecce": "Лечче", "us lecce": "Лечче",
    "empoli": "Эмполи",
    "monza": "Монца", "ac monza": "Монца",
    "venezia": "Венеция",
    "sassuolo": "Сассуоло", "us sassuolo": "Сассуоло",
    "frosinone": "Фрозиноне",
    "pisa": "Пиза", "spezia": "Специя", "cremonese": "Кремонезе", "palermo": "Палермо",
    "sampdoria": "Сампдория", "bari": "Бари", "salernitana": "Салернитана", "modena": "Модена",
    "brescia": "Брешиа", "cesena": "Чезена", "catanzaro": "Катандзаро", "reggiana": "Реджана",

    # Германия
    "bayern": "Бавария", "bayern munich": "Бавария", "fc bayern munich": "Бавария", "fc bayern munchen": "Бавария", "bayern munchen": "Бавария",
    "borussia dortmund": "Боруссия Дортмунд", "dortmund": "Боруссия Дортмунд", "bvb": "Боруссия Дортмунд",
    "bayer leverkusen": "Байер", "bayer 04 leverkusen": "Байер", "leverkusen": "Байер",
    "rb leipzig": "РБ Лейпциг", "leipzig": "РБ Лейпциг",
    "eintracht frankfurt": "Айнтрахт Франкфурт", "frankfurt": "Айнтрахт Франкфурт",
    "stuttgart": "Штутгарт", "vfb stuttgart": "Штутгарт",
    "freiburg": "Фрайбург", "sc freiburg": "Фрайбург",
    "wolfsburg": "Вольфсбург", "vfl wolfsburg": "Вольфсбург",
    "borussia monchengladbach": "Боруссия Мёнхенгладбах", "monchengladbach": "Боруссия Мёнхенгладбах", "gladbach": "Боруссия Мёнхенгладбах",
    "werder bremen": "Вердер", "sv werder bremen": "Вердер",
    "hoffenheim": "Хоффенхайм", "tsg hoffenheim": "Хоффенхайм", "tsg 1899 hoffenheim": "Хоффенхайм",
    "mainz": "Майнц", "mainz 05": "Майнц", "1 fsv mainz 05": "Майнц", "fsv mainz 05": "Майнц",
    "augsburg": "Аугсбург", "fc augsburg": "Аугсбург",
    "union berlin": "Унион Берлин", "1 fc union berlin": "Унион Берлин",
    "st pauli": "Санкт-Паули", "fc st pauli": "Санкт-Паули",
    "heidenheim": "Хайденхайм", "1 fc heidenheim": "Хайденхайм", "1 fc heidenheim 1846": "Хайденхайм",
    "bochum": "Бохум", "vfl bochum": "Бохум",
    "holstein kiel": "Хольштайн Киль",
    "hamburger sv": "Гамбург", "hamburg": "Гамбург",
    "koln": "Кёльн", "fc koln": "Кёльн", "1 fc koln": "Кёльн", "cologne": "Кёльн",
    "hertha bsc": "Герта", "hertha berlin": "Герта",
    "schalke 04": "Шальке 04", "fc schalke 04": "Шальке 04",
    "fortuna dusseldorf": "Фортуна Дюссельдорф",
    "hannover 96": "Ганновер 96",
    "karlsruher sc": "Карлсруэ",
    "sc paderborn 07": "Падерборн", "paderborn": "Падерборн",
    "sv 07 elversberg": "Эльферсберг", "elversberg": "Эльферсберг",
    "1 fc kaiserslautern": "Кайзерслаутерн", "kaiserslautern": "Кайзерслаутерн",
    "1 fc nurnberg": "Нюрнберг", "nurnberg": "Нюрнберг",
    "1 fc magdeburg": "Магдебург", "sv darmstadt 98": "Дармштадт", "greuther furth": "Гройтер Фюрт",

    # Франция
    "paris saint germain": "ПСЖ", "paris saint-germain": "ПСЖ", "psg": "ПСЖ", "paris sg": "ПСЖ",
    "marseille": "Марсель", "olympique de marseille": "Марсель", "olympique marseille": "Марсель",
    "monaco": "Монако", "as monaco": "Монако",
    "lille": "Лилль", "losc lille": "Лилль", "losc": "Лилль",
    "lyon": "Лион", "olympique lyonnais": "Лион", "olympique lyon": "Лион",
    "nice": "Ницца", "ogc nice": "Ницца",
    "lens": "Ланс", "rc lens": "Ланс",
    "rennes": "Ренн", "stade rennais": "Ренн", "stade rennais fc": "Ренн",
    "brest": "Брест", "stade brestois": "Брест", "stade brestois 29": "Брест",
    "strasbourg": "Страсбур", "rc strasbourg": "Страсбур", "rc strasbourg alsace": "Страсбур",
    "toulouse": "Тулуза", "toulouse fc": "Тулуза",
    "reims": "Реймс", "stade de reims": "Реймс",
    "nantes": "Нант", "fc nantes": "Нант",
    "auxerre": "Осер", "aj auxerre": "Осер",
    "angers": "Анже", "angers sco": "Анже",
    "saint etienne": "Сент-Этьен", "saint-etienne": "Сент-Этьен", "as saint-etienne": "Сент-Этьен",
    "le havre": "Гавр", "le havre ac": "Гавр",
    "montpellier": "Монпелье", "montpellier hsc": "Монпелье",
    "lorient": "Лорьян", "fc lorient": "Лорьян",
    "metz": "Мец", "fc metz": "Мец",
    "paris fc": "Париж", "bordeaux": "Бордо", "caen": "Кан", "guingamp": "Генгам", "amiens": "Амьен",

    # Нидерланды, Португалия, Бельгия, Шотландия, Турция, Греция, Европа
    "psv": "ПСВ", "psv eindhoven": "ПСВ",
    "ajax": "Аякс", "afc ajax": "Аякс",
    "feyenoord": "Фейеноорд", "feyenoord rotterdam": "Фейеноорд",
    "az alkmaar": "АЗ Алкмар", "az": "АЗ Алкмар",
    "twente": "Твенте", "fc twente": "Твенте",
    "utrecht": "Утрехт", "fc utrecht": "Утрехт",
    "nec nijmegen": "НЕК", "nec": "НЕК",
    "sparta rotterdam": "Спарта Роттердам",
    "heerenveen": "Херенвен", "sc heerenveen": "Херенвен",
    "fortuna sittard": "Фортуна Ситтард",
    "go ahead eagles": "Гоу Эхед Иглз",
    "groningen": "Гронинген", "fc groningen": "Гронинген",
    "pec zwolle": "Зволле", "heracles almelo": "Хераклес", "nac breda": "НАК Бреда",
    "excelsior": "Эксельсиор", "willem ii": "Виллем II", "willem ii tilburg": "Виллем II",
    "ado den haag": "АДО Ден Хааг", "sc telstar": "Телстар", "rkc waalwijk": "Валвейк", "almere city": "Алмере Сити",
    "benfica": "Бенфика", "sl benfica": "Бенфика",
    "porto": "Порту", "fc porto": "Порту",
    "sporting": "Спортинг", "sporting cp": "Спортинг", "sporting lisbon": "Спортинг",
    "braga": "Брага", "sc braga": "Брага",
    "vitoria guimaraes": "Витория Гимарайнш", "vitoria sc": "Витория Гимарайнш",
    "gil vicente": "Жил Висенте", "fc arouca": "Арока", "arouca": "Арока",
    "casa pia": "Каза Пия", "fc alverca": "Алверка", "famalicao": "Фамаликан",
    "rio ave": "Риу Аве", "estoril": "Эшторил", "estoril praia": "Эшторил",
    "boavista": "Боавишта", "moreirense": "Морейренсе", "santa clara": "Санта-Клара",
    "nacional": "Насьонал", "farense": "Фаренсе", "estrela amadora": "Эштрела",
    "club brugge": "Брюгге", "anderlecht": "Андерлехт", "rsc anderlecht": "Андерлехт",
    "union saint-gilloise": "Юнион", "royale union saint-gilloise": "Юнион", "union sg": "Юнион",
    "genk": "Генк", "krc genk": "Генк", "gent": "Гент", "kaa gent": "Гент",
    "royal antwerp": "Антверпен", "antwerp": "Антверпен", "standard liege": "Стандард",
    "celtic": "Селтик", "rangers": "Рейнджерс", "heart of midlothian": "Хартс", "hearts": "Хартс",
    "aberdeen": "Абердин", "hibernian": "Хиберниан",
    "galatasaray": "Галатасарай", "fenerbahce": "Фенербахче", "besiktas": "Бешикташ",
    "trabzonspor": "Трабзонспор", "istanbul basaksehir": "Башакшехир", "basaksehir": "Башакшехир",
    "olympiacos": "Олимпиакос", "panathinaikos": "Панатинаикос", "aek athens": "АЕК Афины", "paok": "ПАОК",
    "red bull salzburg": "Зальцбург", "rb salzburg": "Зальцбург", "sturm graz": "Штурм", "rapid wien": "Рапид Вена",
    "young boys": "Янг Бойз", "bsc young boys": "Янг Бойз", "fc basel": "Базель", "basel": "Базель",
    "dinamo zagreb": "Динамо Загреб", "hajduk split": "Хайдук",
    "red star belgrade": "Црвена Звезда", "crvena zvezda": "Црвена Звезда", "partizan": "Партизан",
    "slavia prague": "Славия Прага", "sparta prague": "Спарта Прага", "viktoria plzen": "Виктория Пльзень",
    "shakhtar donetsk": "Шахтёр Донецк", "dynamo kyiv": "Динамо Киев",
    "ferencvaros": "Ференцварош", "fcsb": "ФКСБ", "legia warsaw": "Легия", "lech poznan": "Лех",
    "fc copenhagen": "Копенгаген", "copenhagen": "Копенгаген", "fc midtjylland": "Мидтьюлланн",
    "bodo glimt": "Будё-Глимт", "bodo/glimt": "Будё-Глимт", "molde": "Мольде", "malmo ff": "Мальмё",
    "qarabag": "Карабах", "slovan bratislava": "Слован Братислава", "ludogorets": "Лудогорец",

    # Россия
    "zenit": "Зенит", "zenit st petersburg": "Зенит", "zenit saint petersburg": "Зенит", "fc zenit": "Зенит",
    "spartak moscow": "Спартак", "fk spartak moskva": "Спартак", "spartak moskva": "Спартак",
    "cska moscow": "ЦСКА", "pfc cska moscow": "ЦСКА", "cska moskva": "ЦСКА",
    "krasnodar": "Краснодар", "fk krasnodar": "Краснодар", "fc krasnodar": "Краснодар",
    "dynamo moscow": "Динамо Москва", "dinamo moscow": "Динамо Москва", "dinamo moskva": "Динамо Москва",
    "lokomotiv moscow": "Локомотив", "lokomotiv moskva": "Локомотив",
    "rostov": "Ростов", "fk rostov": "Ростов", "fc rostov": "Ростов",
    "rubin kazan": "Рубин", "rubin": "Рубин",
    "krylya sovetov": "Крылья Советов", "krylia sovetov": "Крылья Советов", "krylya sovetov samara": "Крылья Советов",
    "akhmat grozny": "Ахмат", "akhmat": "Ахмат",
    "akron togliatti": "Акрон", "akron tolyatti": "Акрон", "akron": "Акрон",
    "pari nizhny novgorod": "Пари НН", "nizhny novgorod": "Пари НН",
    "orenburg": "Оренбург", "fk orenburg": "Оренбург",
    "fakel voronezh": "Факел", "fakel": "Факел",
    "khimki": "Химки", "fk khimki": "Химки",
    "dinamo makhachkala": "Динамо Махачкала", "dynamo makhachkala": "Динамо Махачкала",
    "baltika": "Балтика", "baltika kaliningrad": "Балтика",
    "sochi": "Сочи", "pfc sochi": "Сочи",
    "ural": "Урал", "ural yekaterinburg": "Урал", "ural ekaterinburg": "Урал",
    "torpedo moscow": "Торпедо", "arsenal tula": "Арсенал Тула",
    "enisey": "Енисей", "enisey krasnoyarsk": "Енисей",
    "rodina moscow": "Родина", "rodina": "Родина",
    "chernomorets novorossiysk": "Черноморец", "ska khabarovsk": "СКА-Хабаровск",
    "shinnik yaroslavl": "Шинник", "alania vladikavkaz": "Алания",
    "neftekhimik": "Нефтехимик", "rotor volgograd": "Ротор", "ufa": "Уфа",
    "sokol saratov": "Сокол", "tyumen": "Тюмень", "kamaz": "КАМАЗ", "chayka": "Чайка", "amkar perm": "Амкар",

    # Мир
    "flamengo": "Фламенго", "palmeiras": "Палмейрас", "botafogo": "Ботафого",
    "sao paulo": "Сан-Паулу", "corinthians": "Коринтианс", "santos": "Сантос",
    "gremio": "Гремио", "internacional": "Интернасьонал", "fluminense": "Флуминенсе",
    "atletico mineiro": "Атлетико Минейро", "cruzeiro": "Крузейро", "bahia": "Баия",
    "river plate": "Ривер Плейт", "boca juniors": "Бока Хуниорс", "racing club": "Расинг",
    "independiente": "Индепендьенте", "san lorenzo": "Сан-Лоренсо", "estudiantes": "Эстудиантес",
    "inter miami": "Интер Майами", "la galaxy": "ЛА Гэлакси", "los angeles fc": "Лос-Анджелес",
    "new york city fc": "Нью-Йорк Сити", "new york red bulls": "Нью-Йорк Ред Буллз",
    "al hilal": "Аль-Хиляль", "al-hilal": "Аль-Хиляль",
    "al nassr": "Аль-Наср", "al-nassr": "Аль-Наср",
    "al ittihad": "Аль-Иттихад", "al-ittihad": "Аль-Иттихад",
    "al ahli": "Аль-Ахли", "al-ahli": "Аль-Ахли",
    "club america": "Америка", "chivas guadalajara": "Гвадалахара", "monterrey": "Монтеррей", "tigres uanl": "Тигрес",
}

_CLUB_WORD_MAP: dict[str, str] = {
    "united": "Юнайтед", "utd": "Юнайтед", "city": "Сити", "town": "Таун", "county": "Каунти",
    "athletic": "Атлетик", "atletico": "Атлетико", "sporting": "Спортинг", "real": "Реал",
    "rovers": "Роверс", "wanderers": "Уондерерс", "albion": "Альбион", "rangers": "Рейнджерс",
    "hotspur": "Хотспур", "forest": "Форест", "palace": "Пэлас", "villa": "Вилла", "park": "Парк",
    "olympique": "Олимпик", "stade": "Стад", "saint": "Сен", "st": "Сен", "racing": "Расинг",
    "dynamo": "Динамо", "dinamo": "Динамо", "spartak": "Спартак", "lokomotiv": "Локомотив",
    "torpedo": "Торпедо", "borussia": "Боруссия", "eintracht": "Айнтрахт", "fortuna": "Фортуна",
    "union": "Унион", "inter": "Интер", "club": "Клуб", "deportivo": "Депортиво",
    "young": "Янг", "boys": "Бойз", "red": "Ред", "star": "Стар", "bull": "Булл",
    "north": "Норт", "south": "Саут", "east": "Ист", "west": "Вест", "new": "Нью",
    "women": "(ж)", "ladies": "(ж)", "youth": "(мол.)", "reserves": "(рез.)", "ii": "II", "b": "Б",
    "moscow": "Москва", "moskva": "Москва", "petersburg": "Петербург", "london": "Лондон",
    "madrid": "Мадрид", "berlin": "Берлин", "paris": "Париж", "rome": "Рим", "prague": "Прага",
    "vienna": "Вена", "wien": "Вена", "athens": "Афины", "warsaw": "Варшава", "rotterdam": "Роттердам",
    "amsterdam": "Амстердам", "lisbon": "Лиссабон", "munich": "Мюнхен", "munchen": "Мюнхен",
}

_CLUB_DROP_PREFIXES = {
    "fc", "cf", "ac", "as", "ss", "sc", "sv", "tsg", "vfb", "vfl", "fsv", "fk", "pfc", "afc",
    "rc", "rcd", "ud", "cd", "sd", "ca", "ogc", "aj", "us", "sl", "krc", "kaa", "rsc", "bsc",
    "hsc", "sco", "losc", "bc", "ssc", "acf",
}

PEOPLE_RU: dict[str, str] = {
    "haaland": "Холанн", "erling haaland": "Эрлинг Холанн",
    "mbappe": "Мбаппе", "kylian mbappe": "Килиан Мбаппе",
    "salah": "Салах", "mohamed salah": "Мохамед Салах",
    "saka": "Сака", "bukayo saka": "Букайо Сака",
    "bellingham": "Беллингем", "jude bellingham": "Джуд Беллингем",
    "vinicius junior": "Винисиус Жуниор", "vinicius jr": "Винисиус Жуниор", "vinicius": "Винисиус",
    "yamal": "Ямаль", "lamine yamal": "Ламин Ямаль",
    "pedri": "Педри", "gavi": "Гави", "lewandowski": "Левандовски", "robert lewandowski": "Роберт Левандовски",
    "raphinha": "Рафинья", "kane": "Кейн", "harry kane": "Гарри Кейн",
    "musiala": "Мусиала", "jamal musiala": "Джамал Мусиала", "wirtz": "Вирц", "florian wirtz": "Флориан Вирц",
    "palmer": "Палмер", "cole palmer": "Коул Палмер", "foden": "Фоден", "phil foden": "Фил Фоден",
    "de bruyne": "Де Брёйне", "kevin de bruyne": "Кевин Де Брёйне", "rodri": "Родри",
    "odegaard": "Эдегор", "martin odegaard": "Мартин Эдегор", "rice": "Райс", "declan rice": "Деклан Райс",
    "saliba": "Салиба", "william saliba": "Вильям Салиба", "havertz": "Хаверц", "kai havertz": "Кай Хаверц",
    "van dijk": "ван Дейк", "virgil van dijk": "Вирджил ван Дейк", "alexander-arnold": "Александер-Арнольд",
    "mac allister": "Мак Аллистер", "luis diaz": "Луис Диас", "isak": "Исак", "alexander isak": "Александер Исак",
    "son": "Сон Хын Мин", "heung-min son": "Сон Хын Мин", "bruno fernandes": "Бруну Фернандеш",
    "rashford": "Рэшфорд", "martinez": "Мартинес", "lautaro martinez": "Лаутаро Мартинес",
    "barella": "Барелла", "thuram": "Тюрам", "leao": "Леау", "rafael leao": "Рафаэл Леау",
    "vlahovic": "Влахович", "osimhen": "Осимхен", "kvaratskhelia": "Кварацхелия", "khvicha kvaratskhelia": "Хвича Кварацхелия",
    "dembele": "Дембеле", "ousmane dembele": "Усман Дембеле", "barcola": "Баркола", "hakimi": "Хакими",
    "donnarumma": "Доннарумма", "courtois": "Куртуа", "alisson": "Алиссон", "neuer": "Нойер", "ter stegen": "Тер Штеген",
    "messi": "Месси", "lionel messi": "Лионель Месси", "cristiano ronaldo": "Криштиану Роналду", "ronaldo": "Роналду",
    "neymar": "Неймар", "griezmann": "Гризманн", "julian alvarez": "Хулиан Альварес", "rodrygo": "Родриго",
    "valverde": "Вальверде", "modric": "Модрич", "gyokeres": "Дьёкереш", "viktor gyokeres": "Виктор Дьёкереш",
    "golovin": "Головин", "aleksandr golovin": "Александр Головин", "miranchuk": "Миранчук", "safonov": "Сафонов",
    "glushenkov": "Глушенков", "tyukavin": "Тюкавин", "spertsyan": "Сперцян", "batrakov": "Батраков", "barinov": "Баринов",
    "guardiola": "Гвардиола", "pep guardiola": "Пеп Гвардиола",
    "arteta": "Артета", "mikel arteta": "Микель Артета",
    "slot": "Слот", "arne slot": "Арне Слот",
    "ancelotti": "Анчелотти", "carlo ancelotti": "Карло Анчелотти",
    "flick": "Флик", "hansi flick": "Ханси Флик",
    "simeone": "Симеоне", "diego simeone": "Диего Симеоне",
    "alonso": "Алонсо", "xabi alonso": "Хаби Алонсо",
    "inzaghi": "Индзаги", "simone inzaghi": "Симоне Индзаги",
    "conte": "Конте", "antonio conte": "Антонио Конте",
    "gasperini": "Гасперини", "gian piero gasperini": "Джан Пьеро Гасперини",
    "luis enrique": "Луис Энрике", "kompany": "Компани", "vincent kompany": "Венсан Компани",
    "amorim": "Аморим", "ruben amorim": "Рубен Аморим", "maresca": "Мареска", "enzo maresca": "Энцо Мареска",
    "emery": "Эмери", "unai emery": "Унаи Эмери", "howe": "Хау", "eddie howe": "Эдди Хау",
    "mourinho": "Моуринью", "jose mourinho": "Жозе Моуринью", "klopp": "Клопп", "tuchel": "Тухель",
    "semak": "Семак", "sergey semak": "Сергей Семак", "karpin": "Карпин", "valery karpin": "Валерий Карпин",
    "musaev": "Мусаев", "galaktionov": "Галактионов", "nikolic": "Николич", "stankovic": "Станкович",
    "michael oliver": "Майкл Оливер", "anthony taylor": "Энтони Тейлор", "simon hooper": "Саймон Хупер",
    "stuart attwell": "Стюарт Аттуэлл", "chris kavanagh": "Крис Кавана", "szymon marciniak": "Шимон Марциняк",
    "clement turpin": "Клеман Тюрпен", "francois letexier": "Франсуа Летексье", "daniele orsato": "Даниэле Орсато",
    "felix zwayer": "Феликс Цвайер", "jesus gil manzano": "Хесус Хиль Мансано",
}

_MULTI_PHONEMES = [
    ("shch", "щ"), ("sch", "ш"), ("tch", "ч"), ("eau", "о"), ("eaux", "о"), ("ough", "о"),
    ("tion", "шн"), ("sion", "жн"), ("ck", "к"), ("ch", "ч"), ("sh", "ш"), ("zh", "ж"),
    ("th", "т"), ("ph", "ф"), ("kh", "х"), ("gh", "г"), ("qu", "кв"), ("cz", "ч"),
    ("sz", "ш"), ("rz", "ж"), ("dz", "дз"), ("tz", "ц"), ("ts", "ц"), ("ee", "и"),
    ("oo", "у"), ("ou", "у"), ("au", "ау"), ("eu", "ё"), ("ai", "ай"), ("ei", "ей"),
    ("ey", "ей"), ("ay", "ей"), ("oy", "ой"), ("ya", "я"), ("yu", "ю"), ("yo", "ё"),
    ("ye", "е"), ("ja", "я"), ("ju", "ю"), ("jo", "йо"), ("je", "е"), ("ll", "лл"),
]
_SINGLE_PHONEMES = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х",
    "i": "и", "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п",
    "q": "к", "r": "р", "s": "с", "t": "т", "u": "у", "v": "в", "w": "у", "x": "кс",
    "y": "й", "z": "з",
}


def transliterate_latin_word(word: str) -> str:
    if not word or is_cyrillic(word) or not _LAT_RE.search(word):
        return word
    if word.isupper() and 2 <= len(word) <= 4 and word.isalpha():
        return "".join(_SINGLE_PHONEMES.get(c.lower(), c).upper() for c in word)

    cap = word[0].isupper()
    s = _strip_accents(word).lower()
    s = re.sub(r"c(?=[eiy])", "s", s)

    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        matched = False
        for src, dst in _MULTI_PHONEMES:
            if s.startswith(src, i):
                out.append(dst)
                i += len(src)
                matched = True
                break
        if matched:
            continue
        ch = s[i]
        if ch == "y" and i == n - 1:
            out.append("и")
        elif ch == "e" and i == n - 1 and n >= 4 and s[i - 1] not in "aeiou":
            pass
        else:
            out.append(_SINGLE_PHONEMES.get(ch, ch))
        i += 1

    res = "".join(out)
    if cap and res:
        res = res[0].upper() + res[1:]
    return res


def localize_country(country: str | None) -> str:
    raw = (country or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    k = _norm_key(raw)
    if k in COUNTRIES_RU:
        return COUNTRIES_RU[k]
    if "(" in raw:
        head, tail = raw.split("(", 1)
        return f"{localize_country(head.strip())} ({tail}"
    return " ".join(transliterate_latin_word(w) for w in raw.split())


def localize_league(league: str | None, country: str = "") -> str:
    raw = (league or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    k = _norm_key(raw)
    if k in LEAGUES_RU:
        base = LEAGUES_RU[k]
        c_low = _norm_key(country)
        if k == "premier league" and c_low == "england":
            return "АПЛ (Премьер-лига)"
        if k == "premier league" and c_low == "russia":
            return "РПЛ (Премьер-лига)"
        return base

    repl = [
        (r"\bUEFA Champions League\b", "Лига чемпионов УЕФА"),
        (r"\bUEFA Europa League\b", "Лига Европы УЕФА"),
        (r"\bUEFA Conference League\b", "Лига конференций УЕФА"),
        (r"\bPremier League\b", "Премьер-лига"),
        (r"\bSuper League\b", "Суперлига"),
        (r"\bFirst Division\b", "Первый дивизион"),
        (r"\bSecond Division\b", "Второй дивизион"),
        (r"\bDivision\b", "Дивизион"),
        (r"\bLeague\b", "Лига"),
        (r"\bSuper Cup\b", "Суперкубок"),
        (r"\bCup\b", "Кубок"),
        (r"\bChampionship\b", "Чемпионшип"),
        (r"\bQualification\b", "Квалификация"),
        (r"\bPlay-?offs?\b", "Плей-офф"),
        (r"\bGroup\b", "Группа"),
        (r"\bWomen\b", "(Жен.)"),
        (r"\bFriendlies\b", "Товарищеские матчи"),
    ]
    txt = raw
    for pat, dst in repl:
        txt = re.sub(pat, dst, txt, flags=re.IGNORECASE)
    if not _LAT_RE.search(txt):
        return txt
    parts = [transliterate_latin_word(w) if _LAT_RE.search(w) else w for w in txt.split()]
    return " ".join(parts)


def localize_team(team: str | None) -> str:
    raw = (team or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    k = _norm_key(raw)
    if k in TEAMS_RU:
        return TEAMS_RU[k]
    if k in COUNTRIES_RU:
        return COUNTRIES_RU[k]

    tokens = [w for w in k.split() if w not in _CLUB_DROP_PREFIXES]
    k_clean = " ".join(tokens).strip()
    if k_clean in TEAMS_RU:
        return TEAMS_RU[k_clean]
    if k_clean in COUNTRIES_RU:
        return COUNTRIES_RU[k_clean]

    suffix = ""
    raw_work = raw
    m_suf = re.search(r"(\s+(?:U18|U19|U20|U21|U23|II|B)|-2)\s*$", raw_work, flags=re.IGNORECASE)
    if m_suf:
        suffix = m_suf.group(1)
        raw_work = raw_work[: m_suf.start()].strip()
        k_base = _norm_key(raw_work)
        if k_base in TEAMS_RU:
            return f"{TEAMS_RU[k_base]}{suffix}"

    orig_words = raw_work.split()
    out_words: list[str] = []
    for idx, w in enumerate(orig_words):
        w_clean = _norm_key(w)
        if not w_clean:
            continue
        if (idx == 0 or idx == len(orig_words) - 1) and w_clean in _CLUB_DROP_PREFIXES and len(orig_words) > 1:
            continue
        if w_clean in _CLUB_WORD_MAP:
            out_words.append(_CLUB_WORD_MAP[w_clean])
        elif w_clean in COUNTRIES_RU:
            out_words.append(COUNTRIES_RU[w_clean])
        elif w.isdigit():
            out_words.append(w)
        else:
            if "-" in w:
                sub = [(_CLUB_WORD_MAP.get(_norm_key(p)) or transliterate_latin_word(p)) for p in w.split("-")]
                out_words.append("-".join(sub))
            else:
                out_words.append(transliterate_latin_word(w))

    res = " ".join(out_words).strip() or raw
    return f"{res}{suffix}".strip()


def localize_person_name(name: str | None) -> str:
    raw = (name or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    k = _norm_key(raw)
    if k in PEOPLE_RU:
        return PEOPLE_RU[k]

    m_init = re.match(r"^([A-Za-z])\.\s+(.+)$", raw)
    if m_init:
        init_lat = m_init.group(1).lower()
        rest = m_init.group(2).strip()
        init_ru = _SINGLE_PHONEMES.get(init_lat, init_lat).upper()[:1]
        rest_k = _norm_key(rest)
        if rest_k in PEOPLE_RU:
            return f"{init_ru}. {PEOPLE_RU[rest_k]}"
        return f"{init_ru}. {localize_person_name(rest)}"

    particles = {
        "van": "ван", "de": "де", "da": "да", "di": "ди", "del": "дель",
        "dos": "дос", "du": "дю", "le": "ле", "la": "ла", "el": "эль", "al": "аль",
    }
    words = raw.split()
    out = []
    for w in words:
        wk = _norm_key(w)
        if wk in PEOPLE_RU:
            out.append(PEOPLE_RU[wk])
        elif wk in particles:
            out.append(particles[wk])
        elif "-" in w:
            out.append("-".join(PEOPLE_RU.get(_norm_key(p)) or transliterate_latin_word(p) for p in w.split("-")))
        else:
            out.append(transliterate_latin_word(w))
    return " ".join(out)


def localize_match_label(label: str | None) -> str:
    raw = (label or "").strip()
    if not raw:
        return raw
    for sep in (" — ", " - ", " vs ", " v "):
        if sep in raw:
            h, a = raw.split(sep, 1)
            return f"{localize_team(h)} — {localize_team(a)}"
    return raw


POSITIONS_RU: dict[str, str] = {
    "g": "ВРТ", "gk": "ВРТ", "goalkeeper": "Вратарь",
    "d": "ЗАЩ", "df": "ЗАЩ", "defender": "Защитник",
    "cb": "ЦЗ", "lb": "ЛЗ", "rb": "ПЗ", "lwb": "ЛФЗ", "rwb": "ПФЗ", "sw": "ЛБ",
    "m": "ПЗЩ", "mf": "ПЗЩ", "midfielder": "Полузащитник",
    "dm": "ОПЗ", "cdm": "ОПЗ", "cm": "ЦПЗ", "am": "АПЗ", "cam": "АПЗ", "lm": "ЛПЗ", "rm": "ППЗ",
    "f": "НАП", "fw": "НАП", "forward": "Нападающий", "attacker": "Нападающий",
    "st": "ЦН", "cf": "ЦН", "lw": "ЛВ", "rw": "ПВ", "ss": "ОН",
}


def localize_position(pos: str | None) -> str:
    raw = (pos or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    return POSITIONS_RU.get(raw.lower(), raw)


def localize_foot(foot: str | None) -> str:
    raw = (foot or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    return {"right": "Правая", "left": "Левая", "both": "Обе"}.get(raw.lower(), raw)


TACTICS_RU: dict[str, str] = {
    "attacking": "Атакующий", "very attacking": "Сверхатакующий",
    "balanced": "Сбалансированный", "defensive": "Оборонительный", "very defensive": "Глубокая оборона",
    "counter_attacking": "Контратакующий", "counter-attacking": "Контратакующий", "counter attacking": "Контратакующий",
    "possession": "Контроль мяча", "possession-based": "Контроль мяча", "tiki-taka": "Контроль мяча",
    "high_press": "Высокий прессинг", "high press": "Высокий прессинг", "gegenpressing": "Контрпрессинг",
    "direct": "Вертикальный футбол", "long_ball": "Длинные передачи", "pragmatic": "Прагматичный",
    "wing_play": "Игра через фланги", "park_the_bus": "Низкий блок",
    "high": "Высокая", "medium": "Средняя", "mid": "Средняя", "low": "Низкая", "deep": "Глубокая",
    "strict": "Строгая", "clean": "Корректная", "aggressive": "Жёсткая", "moderate": "Умеренная",
}


def localize_tactic(val: str | None) -> str:
    raw = (val or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    low = raw.lower().replace("_", " ").strip()
    return TACTICS_RU.get(raw.lower()) or TACTICS_RU.get(low) or raw


INJURIES_RU: dict[str, str] = {
    "injured": "Травма", "injury": "Травма", "unknown": "Травма", "unknown injury": "Травма",
    "suspended": "Дисквалификация", "suspension": "Дисквалификация",
    "red card": "Красная карточка", "yellow cards": "Перебор жёлтых карточек", "yellow card": "Дисквалификация (ЖК)",
    "doubtful": "Под вопросом", "questionable": "Под вопросом", "available": "Доступен",
    "knee": "Травма колена", "knee injury": "Травма колена",
    "hamstring": "Травма задней поверхности бедра", "hamstring injury": "Травма задней поверхности бедра",
    "ankle": "Травма голеностопа", "ankle injury": "Травма голеностопа",
    "muscle": "Мышечная травма", "muscle injury": "Мышечная травма", "muscular": "Мышечная травма",
    "calf": "Травма икроножной мышцы", "calf injury": "Травма икроножной мышцы",
    "groin": "Травма паха", "groin injury": "Травма паха",
    "thigh": "Травма бедра", "thigh injury": "Травма бедра",
    "shoulder": "Травма плеча", "shoulder injury": "Травма плеча",
    "back": "Травма спины", "back injury": "Травма спины",
    "foot": "Травма стопы", "foot injury": "Травма стопы",
    "hip": "Травма тазобедренного сустава", "hip injury": "Травма тазобедренного сустава",
    "achilles": "Травма ахилла", "achilles tendon": "Травма ахиллова сухожилия",
    "cruciate ligament": "Разрыв крестообразных связок", "acl": "Разрыв крестообразных связок",
    "cruciate ligament tear": "Разрыв крестообразных связок", "acl injury": "Разрыв крестообразных связок",
    "meniscus": "Травма мениска", "illness": "Болезнь", "sick": "Болезнь", "virus": "Вирус",
    "knock": "Ушиб", "concussion": "Сотрясение мозга", "head injury": "Травма головы",
    "broken leg": "Перелом ноги", "fracture": "Перелом", "surgery": "После операции",
    "lack of fitness": "Не в оптимальной форме", "rest": "Отдых", "personal reasons": "Личные причины",
    "international duty": "Вызов в сборную", "inactive": "Вне заявки", "coach decision": "Решение тренера",
}


def localize_injury(reason: str | None) -> str:
    raw = (reason or "").strip()
    if not raw:
        return raw
    tail = ""
    m = re.search(r"(\s*\([^)]+\))\s*$", raw)
    base = raw
    if m:
        tail = m.group(1)
        base = raw[: m.start()].strip()
    if not base or is_cyrillic(base):
        return raw
    low = base.lower().replace("_", " ")
    if low in INJURIES_RU:
        return f"{INJURIES_RU[low]}{tail}"
    for k, v in sorted(INJURIES_RU.items(), key=lambda kv: len(kv[0]), reverse=True):
        if k in low:
            return f"{v}{tail}"
    return raw


def localize_transfer_type(tt: str | None) -> str:
    raw = (tt or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    low = raw.lower().replace("_", " ").replace("-", " ")
    mapping = {
        "permanent": "Трансфер", "transfer": "Трансфер", "paid": "Трансфер",
        "loan": "Аренда", "on loan": "Аренда",
        "end of loan": "Возврат из аренды", "loan return": "Возврат из аренды", "return from loan": "Возврат из аренды",
        "free": "Свободный агент", "free transfer": "Свободный агент", "free agent": "Свободный агент",
        "undisclosed": "Сумма не раскрыта", "youth": "Из академии", "promoted": "Из академии",
        "retired": "Завершил карьеру", "released": "Расторжение контракта",
    }
    for k, v in sorted(mapping.items(), key=lambda kv: len(kv[0]), reverse=True):
        if low == k or k in low:
            return v
    return raw


def localize_zone_label(label: str | None) -> str:
    raw = (label or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    low = raw.lower()
    rules = [
        ("champions league qualification", "Квалификация Лиги чемпионов"),
        ("champions league", "Лига чемпионов"),
        ("europa league qualification", "Квалификация Лиги Европы"),
        ("europa league", "Лига Европы"),
        ("conference league qualification", "Квалификация Лиги конференций"),
        ("conference league", "Лига конференций"),
        ("promotion playoff", "Стыки за повышение"),
        ("promotion play-off", "Стыки за повышение"),
        ("promotion", "Повышение в классе"),
        ("relegation playoff", "Стыковые матчи за выживание"),
        ("relegation play-off", "Стыковые матчи за выживание"),
        ("relegation", "Зона вылета"),
        ("championship round", "Чемпионский раунд"),
        ("championship", "Чемпионство"),
        ("playoff", "Плей-офф"),
        ("play-off", "Плей-офф"),
        ("qualification", "Квалификация"),
        ("next round", "Выход в следующий раунд"),
    ]
    for pat, dst in rules:
        if pat in low:
            return dst
    return raw


def localize_period(period: str | None) -> str:
    raw = (period or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    low = raw.lower()
    mp = {
        "1h": "1-й тайм", "1st half": "1-й тайм", "first half": "1-й тайм",
        "2h": "2-й тайм", "2nd half": "2-й тайм", "second half": "2-й тайм",
        "ht": "Перерыв", "halftime": "Перерыв", "half time": "Перерыв",
        "et": "Доп. время", "extra time": "Доп. время", "aet": "После доп. времени",
        "pen": "Пенальти", "penalties": "Серия пенальти",
        "ft": "Завершён", "ended": "Завершён", "finished": "Завершён",
        "ns": "Не начался", "not started": "Не начался", "scheduled": "Запланирован",
        "postponed": "Перенесён", "cancelled": "Отменён", "interrupted": "Прерван",
        "live": "В эфире", "inprogress": "В игре",
    }
    return mp.get(low, raw)


def localize_weather_desc(desc: str | None) -> str:
    raw = (desc or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    low = raw.lower()
    mp = {
        "clear": "Ясно", "sunny": "Солнечно", "cloudy": "Облачно", "partly cloudy": "Переменная облачность",
        "overcast": "Пасмурно", "rain": "Дождь", "light rain": "Небольшой дождь", "heavy rain": "Сильный дождь",
        "drizzle": "Морось", "snow": "Снег", "light snow": "Небольшой снег", "heavy snow": "Снегопад",
        "fog": "Туман", "mist": "Дымка", "thunderstorm": "Гроза", "windy": "Ветрено", "indoor": "Крытый стадион",
    }
    for k, v in sorted(mp.items(), key=lambda kv: len(kv[0]), reverse=True):
        if low == k or k in low:
            return v
    return raw


def localize_round(round_str: str | None) -> str:
    raw = (round_str or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    m = re.match(r"^(?:Round|Matchday|Matchweek|Regular Season\s*-\s*)\s*(\d+)$", raw, flags=re.IGNORECASE)
    if m:
        return f"Тур {m.group(1)}"
    low = raw.lower()
    mp = {
        "final": "Финал", "semi-finals": "Полуфинал", "semi-final": "Полуфинал", "semifinal": "Полуфинал",
        "quarter-finals": "1/4 финала", "quarter-final": "1/4 финала", "quarterfinal": "1/4 финала",
        "round of 16": "1/8 финала", "round of 32": "1/16 финала", "round of 64": "1/32 финала",
        "group stage": "Групповой этап", "league phase": "Общий этап", "play-offs": "Плей-офф",
        "3rd place": "Матч за 3-е место",
    }
    return mp.get(low, raw)


def localize_shot_situation(sit: str | None) -> str:
    raw = (sit or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    low = raw.lower().replace("_", "-")
    return {
        "assisted": "с передачи", "open-play": "с игры", "regular": "с игры",
        "corner": "после углового", "set-piece": "со стандарта", "free-kick": "со штрафного",
        "direct-free-kick": "прямой штрафной", "penalty": "пенальти", "fast-break": "контратака",
        "throw-in-set-piece": "после аута", "individual": "индивидуальный проход",
    }.get(low, raw)


def localize_shot_body(body: str | None) -> str:
    raw = (body or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    low = raw.lower().replace("_", "-")
    return {
        "right-foot": "правой ногой", "right foot": "правой ногой",
        "left-foot": "левой ногой", "left foot": "левой ногой",
        "head": "головой", "header": "головой", "other": "другой частью тела",
    }.get(low, raw)


def localize_incident_reason(reason: str | None, inc_type: str = "") -> str:
    raw = (reason or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    low = raw.lower().replace("_", " ").strip()
    mp = {
        "foul": "Фол", "bad foul": "Грубый фол", "roughing": "Грубая игра",
        "unsportsmanlike conduct": "Неспортивное поведение", "unsporting behavior": "Неспортивное поведение",
        "argument": "Споры с арбитром", "dissent": "Споры с арбитром",
        "time wasting": "Затяжка времени", "delay of game": "Затяжка времени",
        "handball": "Игра рукой", "hand ball": "Игра рукой",
        "simulation": "Симуляция", "diving": "Симуляция",
        "persistent fouling": "Систематические фолы", "professional foul": "Фол последней надежды",
        "violent conduct": "Агрессивное поведение", "offside": "Офсайд",
        "goal confirmed": "Гол засчитан", "goal cancelled": "Гол отменён", "goal disallowed": "Гол отменён",
        "no goal": "Гол не засчитан", "penalty confirmed": "Пенальти назначен",
        "penalty cancelled": "Пенальти отменён", "no penalty": "Пенальти не назначен",
        "red card": "Красная карточка", "yellow card": "Жёлтая карточка",
        "second yellow": "Вторая жёлтая (удаление)", "yellowred": "Вторая жёлтая (удаление)",
        "red card cancelled": "Удаление отменено", "card upgrade": "Красная карточка после VAR",
        "normal goal": "Гол с игры", "regular": "Гол с игры", "own goal": "Автогол",
        "penalty": "С пенальти", "penalty missed": "Незабитый пенальти", "missed penalty": "Незабитый пенальти",
        "assisted": "С передачи", "from corner": "После углового", "free kick": "Со штрафного",
        "injury": "Из-за травмы", "tactical": "Тактическая замена",
    }
    if low in mp:
        return mp[low]
    for k, v in sorted(mp.items(), key=lambda kv: len(kv[0]), reverse=True):
        if k in low:
            return v
    return raw


def localize_incident(inc: dict) -> dict:
    if not isinstance(inc, dict):
        return {}
    out = dict(inc)
    it = str(out.get("type") or "").strip()
    if out.get("player"):
        out["player"] = localize_person_name(str(out["player"]))
    if out.get("player_name"):
        out["player_name"] = localize_person_name(str(out["player_name"]))
    if out.get("player_in"):
        out["player_in"] = localize_person_name(str(out["player_in"]))
    if out.get("player_out"):
        out["player_out"] = localize_person_name(str(out["player_out"]))
    if out.get("assist"):
        out["assist"] = localize_person_name(str(out["assist"]))
    if out.get("reason"):
        out["reason"] = localize_incident_reason(str(out["reason"]), it)
    elif out.get("incident_class"):
        out["reason"] = localize_incident_reason(str(out["incident_class"]), it)
    elif it == "goal":
        out["reason"] = "Гол"
    elif it == "ownGoal":
        out["reason"] = "Автогол"
    elif it == "substitution":
        out["reason"] = "Замена"
    elif it == "penalty_missed":
        out["reason"] = "Незабитый пенальти"
    return out


def _localize_parenthesized_clubs(text: str) -> str:
    def _rep(m: re.Match) -> str:
        inner = m.group(1).strip()
        if not inner or is_cyrillic(inner):
            return m.group(0)
        return f"({localize_team(inner)})"
    return re.sub(r"\(([A-Za-z0-9\s\.\-&'’]+)\)", _rep, text)


_COMMENTARY_RULES: list[tuple[str, str]] = [
    (r"\bFirst Half begins\.?", "Начался первый тайм."),
    (r"\bSecond Half begins\.?", "Начался второй тайм."),
    (r"\bFirst Half ends,?", "Первый тайм завершён,"),
    (r"\bSecond Half ends,?", "Второй тайм завершён,"),
    (r"\bMatch ends,?", "Матч завершён,"),
    (r"\bHalf Time\b", "Перерыв"),
    (r"\bFull Time\b", "Финальный свисток"),
    (r"\bExtra Time First Half begins\.?", "Начался первый дополнительный тайм."),
    (r"\bExtra Time Second Half begins\.?", "Начался второй дополнительный тайм."),
    (r"\bPenalty Shootout begins\.?", "Начинается серия пенальти."),
    (r"\bKick[\-\s]?off\b", "Стартовый свисток"),
    (r"Fourth official has announced (\d+) minutes? of added time\.?", r"Резервный арбитр добавил \1 мин."),
    (r"(\d+) minutes? of added time\.?", r"Добавлено \1 мин."),
    (r"\bDelay in match because of an injury\b", "Пауза в матче из-за травмы"),
    (r"\bDelay in match\b", "Пауза в матче"),
    (r"\bDelay over\. They are ready to continue\.?", "Пауза завершена, игра продолжается."),
    (r"\bVAR Decision:\s*Goal Cancelled\.?", "Решение VAR: гол отменён."),
    (r"\bVAR Decision:\s*No Goal\.?", "Решение VAR: гола нет."),
    (r"\bVAR Decision:\s*Goal Confirmed\.?", "Решение VAR: гол засчитан."),
    (r"\bVAR Decision:\s*Penalty Confirmed\.?", "Решение VAR: пенальти назначен."),
    (r"\bVAR Decision:\s*No Penalty\.?", "Решение VAR: пенальти нет."),
    (r"\bVAR Decision:\s*Card Upgrade\.?", "Решение VAR: показана красная карточка."),
    (r"\bVAR Decision:\s*", "Решение VAR: "),
    (r"\bVAR Check\b", "Проверка VAR"),
    (r"\bOwn Goal by\b", "Автогол! Мяч в свои ворота срезал"),
    (r"\bGoal!\s*", "ГОЛ! "),
    (r"\bconverts the penalty with a\b", "реализует пенальти —"),
    (r"\bPenalty saved!?", "Пенальти отражён!"),
    (r"\bPenalty missed!?", "Пенальти не забит!"),
    (r"\bPenalty conceded by\b", "Пенальти привёз"),
    (r"\bPenalty awarded to\b", "Назначен пенальти в пользу"),
    (r"\bdraws a foul in the penalty area\.?", "зарабатывает пенальти."),
    (r"\bis shown the yellow card for a bad foul\.?", "получает жёлтую карточку за грубый фол."),
    (r"\bis shown the yellow card for excessive celebration\.?", "получает жёлтую карточку за бурное празднование."),
    (r"\bis shown the yellow card for hand ball\.?", "получает жёлтую карточку за игру рукой."),
    (r"\bis shown the yellow card\b", "получает жёлтую карточку"),
    (r"\bYellow card shown to\b", "Жёлтая карточка:"),
    (r"\bis shown the red card for violent conduct\.?", "получает красную карточку за агрессивное поведение."),
    (r"\bis shown the red card\b", "получает красную карточку (удаление)"),
    (r"\bRed card shown to\b", "Красная карточка:"),
    (r"\bSecond yellow card to\b", "Вторая жёлтая карточка и удаление:"),
    (r"\bfor a bad foul\b", "за грубый фол"),
    (r"\bfor unsporting behaviour\b", "за неспортивное поведение"),
    (r"\bfor time wasting\b", "за затяжку времени"),
    (r"\bfor dissent\b", "за споры с арбитром"),
    (r"\bSubstitution,\s*", "Замена: "),
    (r"\breplaces\b", "выходит вместо"),
    (r"\bbecause of an injury\.?", "из-за травмы."),
    (r"\bCorner,\s*", "Угловой: "),
    (r"\bConceded by\b", "мяч выбил"),
    (r"\bOffside,\s*", "Офсайд: "),
    (r"\btries a through ball, but\b", "отдаёт передачу на ход, но"),
    (r"\bis caught offside\.?", "оказывается в офсайде."),
    (r"\bAttempt missed\.?\s*", "Удар мимо ворот. "),
    (r"\bAttempt saved\.?\s*", "Сейв вратаря! "),
    (r"\bAttempt blocked\.?\s*", "Удар заблокирован. "),
    (r"\bleft footed shot\b", "удар левой ногой"),
    (r"\bright footed shot\b", "удар правой ногой"),
    (r"\bheader\b", "удар головой"),
    (r"\bfrom the centre of the box\b", "из центра штрафной"),
    (r"\bfrom the center of the box\b", "из центра штрафной"),
    (r"\bfrom outside the box\b", "из-за пределов штрафной"),
    (r"\bfrom the right side of the box\b", "с правого края штрафной"),
    (r"\bfrom the left side of the box\b", "с левого края штрафной"),
    (r"\bfrom the right side of the six yard box\b", "с правого края вратарской"),
    (r"\bfrom the left side of the six yard box\b", "с левого края вратарской"),
    (r"\bfrom very close range\b", "с близкого расстояния"),
    (r"\bfrom a difficult angle on the right\b", "с острого угла справа"),
    (r"\bfrom a difficult angle on the left\b", "с острого угла слева"),
    (r"\bfrom a difficult angle\b", "с острого угла"),
    (r"\bfrom a direct free kick\b", "прямым ударом со штрафного"),
    (r"\bfrom the penalty spot\b", "с пенальти"),
    (r"\bto the top right corner\b", "в правую девятку"),
    (r"\bto the top left corner\b", "в левую девятку"),
    (r"\bto the bottom right corner\b", "в правый нижний угол"),
    (r"\bto the bottom left corner\b", "в левый нижний угол"),
    (r"\bto the high centre of the goal\b", "под перекладину по центру"),
    (r"\bto the centre of the goal\b", "по центру ворот"),
    (r"\bin the centre of the goal\b", "по центру ворот"),
    (r"\bin the top right corner\b", "в правой девятке"),
    (r"\bin the top left corner\b", "в левой девятке"),
    (r"\bin the bottom right corner\b", "в правом нижнем углу"),
    (r"\bin the bottom left corner\b", "в левом нижнем углу"),
    (r"\bis saved\b", "отражён вратарём"),
    (r"\bsaved\b", "отражён"),
    (r"\bis close, but misses to the right\.?", "проходит рядом с правой штангой."),
    (r"\bis close, but misses to the left\.?", "проходит рядом с левой штангой."),
    (r"\bmisses to the right\.?", "летит правее ворот."),
    (r"\bmisses to the left\.?", "летит левее ворот."),
    (r"\bis too high\.?", "летит выше ворот."),
    (r"\bis high and wide to the right\.?", "летит выше и правее ворот."),
    (r"\bis high and wide to the left\.?", "летит выше и левее ворот."),
    (r"\bhits the bar\b", "попадает в перекладину"),
    (r"\bhits the right post\b", "попадает в правую штангу"),
    (r"\bhits the left post\b", "попадает в левую штангу"),
    (r"\bAssisted by\b", "Голевая передача:"),
    (r"\bwith a cross\b", "после навеса"),
    (r"\bwith a through ball\b", "разрезающим пасом"),
    (r"\bwith a headed pass\b", "скидкой головой"),
    (r"\bfollowing a corner\b", "после углового"),
    (r"\bfollowing a set piece situation\b", "после стандарта"),
    (r"\bfollowing a fast break\b", "в контратаке"),
    (r"\bFoul by\b", "Фол совершил"),
    (r"\bHand ball by\b", "Игра рукой:"),
    (r"\bwins a free kick in the defensive half\.?", "зарабатывает штрафной на своей половине поля."),
    (r"\bwins a free kick in the attacking half\.?", "зарабатывает штрафной на чужой половине поля."),
    (r"\bwins a free kick on the right wing\.?", "зарабатывает штрафной на правом фланге."),
    (r"\bwins a free kick on the left wing\.?", "зарабатывает штрафной на левом фланге."),
    (r"\bwins a free kick\b", "зарабатывает штрафной"),
    (r"\bDangerous play by\b", "Опасная игра:"),
]


def localize_commentary_text(text: str | None) -> str:
    raw = (text or "").strip()
    if not raw or is_cyrillic(raw):
        return raw

    out = _localize_parenthesized_clubs(raw)

    def _rep_score_pair(m: re.Match) -> str:
        t1, g1, t2, g2 = m.group(1).strip(), m.group(2), m.group(3).strip(), m.group(4)
        return f"{localize_team(t1)} {g1}:{g2} {localize_team(t2)}"

    out = re.sub(
        r"\b([A-Z][A-Za-z0-9\.\-'\s]{1,28}?)\s+(\d+),\s+([A-Z][A-Za-z0-9\.\-'\s]{1,28}?)\s+(\d+)",
        _rep_score_pair,
        out,
    )

    for pat, dst in _COMMENTARY_RULES:
        out = re.sub(pat, dst, out, flags=re.IGNORECASE)

    def _rep_prefix_club(m: re.Match) -> str:
        return f"{m.group(1)}{localize_team(m.group(2).strip())}."

    out = re.sub(r"((?:Замена|Угловой|Офсайд):\s+)([A-Z][A-Za-z0-9\.\-'\s]{1,30}?)\.", _rep_prefix_club, out)

    def _rep_person(m: re.Match) -> str:
        cand = m.group(0)
        if cand in ("VAR", "xG", "UEFA", "FIFA", "RPL", "EPL"):
            return cand
        return localize_person_name(cand)

    out = re.sub(
        r"\b[A-Z][a-zA-Z'\-]+(?:\s+(?:(?:van|de|da|di|del|dos|du|le|la|el|al)\s+)?[A-Z][a-zA-Z'\-]+){0,2}\b",
        _rep_person,
        out,
    )
    return re.sub(r"\s+", " ", out).strip()


def localize_metadata_text(text: str | None) -> str:
    raw = (text or "").strip()
    if not raw or is_cyrillic(raw):
        return raw
    out = _localize_parenthesized_clubs(raw)
    repls = [
        (r"\bhave won\b", "выиграли"), (r"\bhas won\b", "выиграл"),
        (r"\bhave lost\b", "проиграли"), (r"\bhas lost\b", "проиграл"),
        (r"\bhave drawn\b", "сыграли вничью"),
        (r"\bhead-to-head meetings\b", "личных встреч"),
        (r"\blast (\d+) meetings\b", r"последних \1 встреч"),
        (r"\blast (\d+) matches\b", r"последних \1 матчей"),
        (r"\blast (\d+) games\b", r"последних \1 игр"),
        (r"\bhome matches\b", "домашних матчей"),
        (r"\baway matches\b", "выездных матчей"),
        (r"\bclean sheets?\b", "сухих матчей"),
        (r"\bgoals per game\b", "голов за игру"),
        (r"\bgoals per match\b", "голов за матч"),
        (r"\bover 2\.5 goals\b", "ТБ 2.5 гола"),
        (r"\bboth teams scored\b", "обе команды забивали"),
        (r"\bunbeaten in\b", "без поражений в"),
        (r"\bwinless in\b", "без побед в"),
        (r"\bagainst\b", "против"),
        (r"\bat home\b", "дома"),
        (r"\baway from home\b", "в гостях"),
    ]
    for pat, dst in repls:
        out = re.sub(pat, dst, out, flags=re.IGNORECASE)
    for eng_k, ru_v in sorted(TEAMS_RU.items(), key=lambda kv: len(kv[0]), reverse=True)[:140]:
        if len(eng_k) >= 5 and eng_k in out.lower():
            out = re.sub(rf"\b{re.escape(eng_k)}\b", ru_v, out, flags=re.IGNORECASE)
    return out


def localize_news_category(cat: str | None) -> str:
    return {
        "injury": "Травма",
        "suspension": "Дисквалификация",
        "rotation": "Ротация",
        "coach": "Тренер",
        "motivation": "Мотивация",
        "general": "Новость",
    }.get((cat or "").strip().lower(), cat or "Новость")


def expand_league_search_terms(query: str) -> list[str]:
    q = (query or "").strip()
    if not q:
        return []
    low = q.lower()
    terms = [q]
    rev_map = {
        "апл": "premier league", "премьер": "premier league",
        "ла лига": "la liga", "лалига": "la liga",
        "серия а": "serie a", "серия б": "serie b",
        "бундеслиг": "bundesliga",
        "лига 1": "ligue 1", "лига 2": "ligue 2",
        "чемпионшип": "championship", "эредивизи": "eredivisie",
        "примейр": "liga portugal",
        "лига чемпион": "champions league", "лч": "champions league",
        "лига европ": "europa league", "ле": "europa league",
        "конференц": "conference league", "рпл": "premier league",
        "суперлиг": "super lig",
    }
    for ru_k, en_v in rev_map.items():
        if ru_k in low and en_v not in terms:
            terms.append(en_v)
    return terms


# ---------------------------------------------------------------------
# 7. КОНТЕКСТНЫЙ РЕКУРСИВНЫЙ ЛОКАЛИЗАТОР ОТВЕТОВ API (/api/*)
# ---------------------------------------------------------------------
_SKIP_KEYS = {
    "id", "external_id", "match_id", "bzz_event_id", "team_id", "player_id", "league_id",
    "home_team_id", "away_team_id", "bzz_home_team_id", "bzz_away_team_id", "from_team_id", "to_team_id",
    "partner_id", "referee_id", "season_id", "event_id",
    "record_hash", "prev_hash", "hash_short", "head_hash", "notary_id",
    "url", "photo", "logo", "home_logo", "away_logo", "league_logo", "team_logo",
    "from_logo", "to_logo", "player_photo", "thumbnail", "source_url",
    "email", "role", "access_mode", "active_provider", "provider",
    "market", "selection", "status", "trust_status", "recommendation", "portfolio",
    "key", "code", "type", "lineup_status", "side", "availability", "change", "card_type",
    "kickoff_at", "kickoff_raw", "kickoff_msk", "date", "ts", "since", "computed_at",
    "updated", "country_code", "primary", "secondary", "checked_at", "mode", "stat", "top_stat",
    "verdict", "ai_verdict", "form", "home_form", "away_form", "form5", "form_home5", "form_away5",
    "shirt_number", "number", "formation", "preferred_formation", "query",
}

_PERSON_CONTAINER_KEYS = {
    "player", "players", "manager", "managers", "referee", "coach", "home_coach", "away_coach",
    "squad", "season_player_stats", "top_players", "heatmaps", "starters", "startXI", "starting_xi",
    "substitutes", "bench", "other", "best_xi",
}
_TEAM_CONTAINER_KEYS = {"team", "teams", "left", "right"}
_LEAGUE_CONTAINER_KEYS = {"league", "top_leagues", "all_leagues", "russian_leagues"}


def _localize_venue_name(val: str) -> str:
    if not val or is_cyrillic(val):
        return val
    s = val
    for pat, dst in (
        (r"\bStadium\b", "Стадион"), (r"\bArena\b", "Арена"),
        (r"\bPark\b", "Парк"), (r"\bStadio\b", "Стадио"),
        (r"\bEstadio\b", "Эстадио"), (r"\bStade\b", "Стад"),
    ):
        s = re.sub(pat, dst, s, flags=re.IGNORECASE)
    return s


def _localize_group_name(val: str) -> str:
    if not val or is_cyrillic(val):
        return val
    return re.sub(r"\bGroup\b", "Группа", val, flags=re.IGNORECASE)


def localize_api_payload(obj, parent_key: str = "", mode_hint: str = ""):
    if isinstance(obj, list):
        if parent_key == "incidents":
            return [localize_incident(x) if isinstance(x, dict) else x for x in obj]
        if parent_key == "commentary":
            res_c = []
            for item in obj:
                if isinstance(item, dict):
                    cp = dict(item)
                    if isinstance(cp.get("text"), str):
                        cp["text"] = localize_commentary_text(cp["text"])
                    res_c.append(cp)
                else:
                    res_c.append(item)
            return res_c
        if parent_key == "positions_detailed":
            return [localize_position(x) if isinstance(x, str) else x for x in obj]
        if parent_key == "fun_facts":
            return [sanitize_public_text(localize_metadata_text(x)) if isinstance(x, str) else x for x in obj]
        if parent_key == "factors":
            return [sanitize_public_text(x) if isinstance(x, str) else x for x in obj]
        if parent_key == "players" and obj and all(isinstance(x, str) for x in obj):
            return [localize_person_name(x) for x in obj]
        if parent_key == "venue_competitions":
            return [localize_league(x) if isinstance(x, str) else x for x in obj]
        return [localize_api_payload(x, parent_key=parent_key, mode_hint=mode_hint) for x in obj]

    if not isinstance(obj, dict):
        return obj

    cur_mode = str(obj.get("mode") or mode_hint or "")

    out = {}
    for k, v in obj.items():
        if v is None:
            out[k] = None
            continue
        if k in ("logo", "home_logo", "away_logo", "league_logo", "team_logo", "from_logo", "to_logo", "player_photo", "photo") and isinstance(v, str):
            out[k] = sanitize_media_url(v)
            continue
        if k == "provider" and isinstance(v, str):
            out[k] = "open"
            continue
        if k in _SKIP_KEYS:
            out[k] = v
            continue

        if isinstance(v, str):
            if k in ("home_team", "away_team", "team_name", "from_team", "to_team", "partner_name", "team"):
                out[k] = localize_team(v)
            elif k in ("home", "away") and parent_key in ("recent_matches", "h2h"):
                out[k] = localize_team(v)
            elif k in ("match_label", "first_leg_label"):
                out[k] = localize_match_label(v)
            elif k in ("league", "league_name"):
                c_hint = str(obj.get("country") or "")
                out[k] = localize_league(v, c_hint)
            elif k in ("country", "nationality"):
                if parent_key == "broadcasts":
                    out[k] = v  # Оставляем ISO-код RU для цветовой подсветки каналов РФ
                else:
                    out[k] = localize_country(v)
            elif k in ("player_name", "referee", "player", "player_in", "player_out", "assist"):
                out[k] = localize_person_name(v)
            elif k in ("position", "specific_position", "pos"):
                out[k] = localize_position(v)
            elif k == "preferred_foot":
                out[k] = localize_foot(v)
            elif k in ("tactical_profile", "team_style", "defensive_line", "discipline"):
                out[k] = localize_tactic(v)
            elif k == "injury_type":
                out[k] = localize_injury(v)
            elif k == "reason" and parent_key == "injuries":
                out[k] = localize_injury(v)
            elif k == "transfer_type":
                out[k] = localize_transfer_type(v)
            elif k == "period":
                out[k] = localize_period(v)
            elif k == "round":
                out[k] = localize_round(v)
            elif k == "sit" and parent_key == "shotmap":
                out[k] = localize_shot_situation(v)
            elif k == "body" and parent_key == "shotmap":
                out[k] = localize_shot_body(v)
            elif k == "description" and parent_key in ("weather", "open_meteo"):
                out[k] = localize_weather_desc(v)
            elif k == "preview" and parent_key == "metadata":
                out[k] = localize_metadata_text(v)
            elif k == "category" and parent_key == "news":
                out[k] = localize_news_category(v)
            elif k == "label" and parent_key in ("zone", "zones"):
                out[k] = localize_zone_label(v)
            elif k == "label" and (" vs " in v or " — " in v):
                out[k] = localize_match_label(v)
            elif k == "name":
                if parent_key in _LEAGUE_CONTAINER_KEYS:
                    out[k] = localize_league(v, str(obj.get("country") or ""))
                elif parent_key == "venue":
                    out[k] = _localize_venue_name(v)
                elif parent_key == "tables":
                    out[k] = _localize_group_name(v)
                elif parent_key in ("left", "right") and cur_mode == "players":
                    out[k] = localize_person_name(v)
                elif parent_key in _TEAM_CONTAINER_KEYS:
                    out[k] = localize_team(v)
                elif parent_key in _PERSON_CONTAINER_KEYS or (parent_key in ("home", "away") and "pos" in obj):
                    out[k] = localize_person_name(v)
                elif parent_key == "broadcasts":
                    out[k] = v
                else:
                    out[k] = v
            elif k == "city":
                out[k] = _CLUB_WORD_MAP.get(_norm_key(v), COUNTRIES_RU.get(_norm_key(v), v))
            elif k in ("reasoning", "message", "note", "source", "details", "summary"):
                out[k] = sanitize_public_text(v)
            else:
                out[k] = sanitize_public_text(v) if any(w in v.lower() for w in ("bzzoiro", "sstats", "clubelo", "pinnacle", "polymarket", "football-data", "ai-scout", "sports.bzzoiro.com")) else v
            continue

        if k == "best_xi" and isinstance(v, dict):
            bxi = dict(v)
            if isinstance(bxi.get("players"), list):
                bxi["players"] = [
                    {
                        **pl,
                        "name": localize_person_name(str(pl.get("name") or "")),
                        "team_name": localize_team(str(pl.get("team_name") or "")),
                        "position_ru": localize_position(str(pl.get("position") or "")),
                    }
                    if isinstance(pl, dict) else pl
                    for pl in bxi["players"]
                ]
            out[k] = bxi
            continue

        if k == "logos" and isinstance(v, dict):
            out[k] = {lk: (sanitize_media_url(lv) if isinstance(lv, str) else lv) for lk, lv in v.items()}
            continue
        out[k] = localize_api_payload(v, parent_key=k, mode_hint=cur_mode)

    return out


# ---------------------------------------------------------------------
# 8. САНИТИЗАЦИЯ ПУБЛИЧНЫХ ОТВЕТОВ (СКРЫТИЕ ИСТОЧНИКОВ API КРОМЕ CC BY 4.0)
# ---------------------------------------------------------------------
_PROVIDER_SCRUB_RULES: list[tuple[str, str]] = [
    (r"https?://sports\.bzzoiro\.com/img/(team|league|player|manager|venue|referee)/(\d+)/?\?([^\"\s]*)", r"/api/media/\1/\2?\3"),
    (r"https?://sports\.bzzoiro\.com/img/(team|league|player|manager|venue|referee)/(\d+)/?", r"/api/media/\1/\2"),
    (r"\bBzzoiro\s*API\s*v?2?\b", "открытые источники"),
    (r"\bBzzoiro\b", "открытые источники"),
    (r"\bSStats\.net\b", "открытые источники"),
    (r"\bSStats\b", "открытые источники"),
    (r"\bClubElo\b", "внешний Elo"),
    (r"\bFootball-Data\.co\.uk\b", "открытые архивы"),
    (r"\bFootball-Data\b", "открытые архивы"),
    (r"\bThe\s*Odds\s*API\b", "рыночная линия"),
    (r"\bOddsPapi\b", "рыночная линия"),
    (r"\bPinnacle\b", "Эталонная линия"),
    (r"\bPolymarket\b", "Рынок предсказаний"),
    (r"\bAI[\-\s]?Scout(\s*v3)?\b", "Модель"),
    (r"\bBSD\s*Rating\b", "Рейтинг игрока"),
    (r"\bBSD\b", "Рейтинг"),
    (r"Bzz\+ClubElo", "ансамбль"),
]


def sanitize_public_text(text: str | None) -> str:
    """Убирает названия закрытых/внутренних API и ИИ-скаута из публичных текстов, сохраняя footbolno.ru и Open-Meteo (CC BY 4.0)."""
    if not text:
        return ""
    out = str(text)
    for pat, dst in _PROVIDER_SCRUB_RULES:
        out = re.sub(pat, dst, out, flags=re.IGNORECASE)
    return out


def sanitize_media_url(url: str | None) -> str | None:
    """Преобразует любые сохранённые в старой БД прямые ссылки sports.bzzoiro.com/img/... в локальный прокси /api/media/..."""
    if not url or not isinstance(url, str):
        return url
    m = re.match(r"^https?://sports\.bzzoiro\.com/img/(team|league|player|manager|venue|referee)/(\d+)/?(?:\?(.*))?$", url.strip())
    if not m:
        return url
    etype, eid, qs = m.group(1), m.group(2), m.group(3) or ""
    params = []
    if "sor=true" in qs or "sor=1" in qs:
        params.append("sor=1")
    if "bg=transparent" in qs or "bg=1" in qs:
        params.append("bg=1")
    return f"/api/media/{etype}/{eid}" + (f"?{'&'.join(params)}" if params else "")
