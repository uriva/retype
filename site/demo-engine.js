/* retype local browser demo engine — 100% client-side, zero dependencies, zero network calls */
(function (root) {
  "use strict";

  // Standard Israeli SI-1452 <-> US QWERTY physical key mapping (matches src/keycodes.rs)
  const EN_TO_HE = {
    "`": ";",
    q: "/",
    w: "'",
    e: "ק",
    r: "ר",
    t: "א",
    y: "ט",
    u: "ו",
    i: "ן",
    o: "ם",
    p: "פ",
    "[": "]",
    "]": "[",
    a: "ש",
    s: "ד",
    d: "ג",
    f: "כ",
    g: "ע",
    h: "י",
    j: "ח",
    k: "ל",
    l: "ך",
    ";": "ף",
    "'": ",",
    z: "ז",
    x: "ס",
    c: "ב",
    v: "ה",
    b: "נ",
    n: "מ",
    m: "צ",
    ",": "ת",
    ".": "ץ",
    "/": ".",
  };

  const HE_TO_EN = {
    "/": "q",
    "'": "w",
    "׳": "w", // Hebrew geresh (U+05F3) often typed/pasted in place of apostrophe
    ק: "e",
    ר: "r",
    א: "t",
    ט: "y",
    ו: "u",
    ן: "i",
    ם: "o",
    פ: "p",
    "]": "[",
    "[": "]",
    ש: "a",
    ד: "s",
    ג: "d",
    כ: "f",
    ע: "g",
    י: "h",
    ח: "j",
    ל: "k",
    ך: "l",
    ף: ";",
    ",": "'",
    ז: "z",
    ס: "x",
    ב: "c",
    ה: "v",
    נ: "b",
    מ: "n",
    צ: "m",
    ת: ",",
    ץ: ".",
    ".": "/",
  };

  // Standard Russian ЙЦУКЕН <-> US QWERTY physical key mapping (matches src/keycodes.rs)
  const EN_TO_RU = {
    "`": "ё",
    "~": "Ё",
    q: "й",
    w: "ц",
    e: "у",
    r: "к",
    t: "е",
    y: "н",
    u: "г",
    i: "ш",
    o: "щ",
    p: "з",
    "[": "х",
    "{": "Х",
    "]": "ъ",
    "}": "Ъ",
    a: "ф",
    s: "ы",
    d: "в",
    f: "а",
    g: "п",
    h: "р",
    j: "о",
    k: "л",
    l: "д",
    ";": "ж",
    ":": "Ж",
    "'": "э",
    '"': "Э",
    z: "я",
    x: "ч",
    c: "с",
    v: "м",
    b: "и",
    n: "т",
    m: "ь",
    ",": "б",
    "<": "Б",
    ".": "ю",
    ">": "Ю",
    "/": ".",
  };

  const RU_TO_EN = {
    ё: "`",
    й: "q",
    ц: "w",
    у: "e",
    к: "r",
    е: "t",
    н: "y",
    г: "u",
    ш: "i",
    щ: "o",
    з: "p",
    х: "[",
    ъ: "]",
    ф: "a",
    ы: "s",
    в: "d",
    а: "f",
    п: "g",
    р: "h",
    о: "j",
    л: "k",
    д: "l",
    ж: ";",
    э: "'",
    я: "z",
    ч: "x",
    с: "c",
    м: "v",
    и: "b",
    т: "n",
    ь: "m",
    б: ",",
    ю: ".",
  };

  // Curated zero-FP English typo dictionary (includes src/detector_space_ctx.rs + high-frequency swaps)
  const EN_TYPOS = {
    aafaik: "afaik",
    aasap: "asap",
    abotu: "about",
    abuot: "about",
    accomodate: "accommodate",
    achievment: "achievement",
    adn: "and",
    adress: "address",
    afaikk: "afaik",
    agressive: "aggressive",
    ahve: "have",
    alwyas: "always",
    anoter: "another",
    anthoer: "another",
    apparantly: "apparently",
    arent: "aren't",
    arguement: "argument",
    awlays: "always",
    beacuse: "because",
    becasue: "because",
    becuase: "because",
    befroe: "before",
    begining: "beginning",
    beofre: "before",
    betwen: "between",
    betwene: "between",
    buisness: "business",
    bussiness: "business",
    cant: "can't",
    clouflare: "cloudflare",
    comming: "coming",
    commited: "committed",
    commitee: "committee",
    compuetr: "computer",
    concious: "conscious",
    copmuter: "computer",
    coudl: "could",
    couldnt: "couldn't",
    cuold: "could",
    definately: "definitely",
    definitly: "definitely",
    developement: "development",
    didnt: "didn't",
    diferent: "different",
    diffrent: "different",
    dilema: "dilemma",
    dillema: "dilemma",
    disapoint: "disappoint",
    disapointed: "disappointed",
    dissapeared: "disappeared",
    dissappear: "disappear",
    doesnt: "doesn't",
    dont: "don't",
    embarass: "embarrass",
    embarassing: "embarrassing",
    enviroment: "environment",
    evrey: "every",
    evry: "every",
    exagerate: "exaggerate",
    existance: "existence",
    ffwiw: "fwiw",
    firts: "first",
    fisrt: "first",
    fomr: "from",
    foriegn: "foreign",
    freind: "friend",
    freinds: "friends",
    gaurantee: "guarantee",
    gerat: "great",
    godo: "good",
    goverment: "government",
    guarentee: "guarantee",
    harrass: "harass",
    harrassment: "harassment",
    hasnt: "hasn't",
    havent: "haven't",
    helo: "hello",
    heloo: "hello",
    hte: "the",
    htis: "this",
    hvae: "have",
    iiirc: "iirc",
    iiiuc: "iiuc",
    iimho: "imho",
    immediatly: "immediately",
    importnat: "important",
    improtant: "important",
    independant: "independent",
    intersting: "interesting",
    intresting: "interesting",
    isnt: "isn't",
    jstu: "just",
    jsut: "just",
    keybaord: "keyboard",
    keyboad: "keyboard",
    keyborad: "keyboard",
    knowledgable: "knowledgeable",
    knwo: "know",
    konw: "know",
    langauge: "language",
    languge: "language",
    liek: "like",
    lkie: "like",
    llmao: "lmao",
    maek: "make",
    maintainance: "maintenance",
    maintenace: "maintenance",
    maintenence: "maintenance",
    managment: "management",
    mesage: "message",
    messaeg: "message",
    milennium: "millennium",
    millenium: "millennium",
    minuts: "minutes",
    mispell: "misspell",
    mispelled: "misspelled",
    mkae: "make",
    mornign: "morning",
    mroning: "morning",
    nad: "and",
    neccessary: "necessary",
    necesary: "necessary",
    nevr: "never",
    nevver: "never",
    nohting: "nothing",
    nothign: "nothing",
    noticable: "noticeable",
    occassion: "occasion",
    occassionally: "occasionally",
    occured: "occurred",
    occurence: "occurrence",
    occuring: "occurring",
    occurrance: "occurrence",
    optino: "option",
    pelase: "please",
    peolpe: "people",
    peopel: "people",
    persistant: "persistent",
    persue: "pursue",
    plase: "please",
    pleaes: "please",
    poeple: "people",
    porbably: "probably",
    posession: "possession",
    poweful: "powerful",
    prefered: "preferred",
    priviledge: "privilege",
    probaly: "probably",
    probelm: "problem",
    problme: "problem",
    profesional: "professional",
    publically: "publicly",
    quesiton: "question",
    qusetion: "question",
    realy: "really",
    reccommend: "recommend",
    recieve: "receive",
    recieved: "received",
    recieving: "receiving",
    recomend: "recommend",
    refered: "referred",
    remeber: "remember",
    remmeber: "remember",
    restaraunt: "restaurant",
    rigth: "right",
    rihgt: "right",
    seperate: "separate",
    seperated: "separated",
    seperately: "separately",
    shoud: "should",
    shoudl: "should",
    shouldnt: "shouldn't",
    smoe: "some",
    soemthing: "something",
    softwrae: "software",
    sofware: "software",
    somthing: "something",
    speling: "spelling",
    succeded: "succeeded",
    succesful: "successful",
    succinet: "succinct",
    sucessful: "successful",
    suprise: "surprise",
    suprised: "surprised",
    taek: "take",
    tahnks: "thanks",
    taht: "that",
    tath: "that",
    teh: "the",
    theri: "their",
    theyre: "they're",
    thier: "their",
    thnak: "thank",
    thnaks: "thanks",
    thnik: "think",
    thoguht: "thought",
    thse: "these",
    thsi: "this",
    tiem: "time",
    tihnk: "think",
    tihs: "this",
    toady: "today",
    todya: "today",
    togehter: "together",
    togther: "together",
    tommorrow: "tomorrow",
    tomorow: "tomorrow",
    trully: "truly",
    ture: "true",
    typign: "typing",
    typng: "typing",
    understnad: "understand",
    undestand: "understand",
    untill: "until",
    usally: "usually",
    usaully: "usually",
    verificable: "verifiable",
    waht: "what",
    wasnt: "wasn't",
    werent: "weren't",
    wether: "whether",
    whcih: "which",
    whihc: "which",
    whta: "what",
    wich: "which",
    wierd: "weird",
    wiht: "with",
    wihtout: "without",
    wihout: "without",
    wolrd: "world",
    wont: "won't",
    woudl: "would",
    wouldnt: "wouldn't",
    writting: "writing",
    wrok: "work",
    wroking: "working",
    wroks: "works",
    wrold: "world",
    wtih: "with",
    wuold: "would",
    yeasterday: "yesterday",
    yesterady: "yesterday",
    youre: "you're",
    yuo: "you",
    yuor: "your",
  };

  // Common English words (protected from EN->HE false positives & accepted for HE->EN switching)
  const EN_WORDS = new Set(
    (
      "a about above across act add after again against age ago air all almost alone along already also always am among an and another any anyone anything app apple apply are area around as ask at auto autocorrect away " +
      "back bad bar base be bear beat because become been before begin behind being believe below best better between big bit black block blog blue board body book both box boy break bring browser build built business but buy by bye " +
      "call came can car card care cargo case cat catch cause center change check child city class clean clear cli click close cloud code coffee cold color come coming company computer config const control cool copy core could country course cover create css curl current cut " +
      "dark data date day dead deal deep default demo desk desktop dev did different do does dog done door down download draw drive drop dry during " +
      "each early earth east easy echo edit else email empty end engine english enough enter error even ever every everyone everything example exit expect experience explain export eye " +
      "face fact fail fair fall false family far fast father feel feet few field file fill final find fine finger finish fire first fish five fix fixed floor flow fly focus follow food foot for force form format forward found four free friend from front full fun function future " +
      "game gave general get git github give given glass go god goes going good google got great green ground group grow guess guy " +
      "had half hand happen happy hard has have he head hear heart heat heavy hebrew hello help her here hey hi high him his history hit hold home hope hot hour house how however html http https human " +
      "i idea if ignore image import in include index info input inside install instead into is issue it its " +
      "job join json just " +
      "keep key keyboard kind knew know known " +
      "land language large last late later launch law layout lead learn least leave left less let letter level life light like line link linux list listen little live local lock log long look loop lose lost lot love low " +
      "mac macos made mail main make man many map mark market match matter may maybe me mean meet member memory men menu message might mind mine minute miss mit mode model modern moment money month more morning most mother move movie much music must my " +
      "name near need never new news next nice night no none normal north not note nothing notice now npm null number " +
      "of off offer office offline often oh ok okay old on once one only open option or order other our out outside over own " +
      "page paid pair paper part party pass past path pause pay people per perhaps person phone photo pick picture piece place plan play please point poor pop post power press pretty price print privacy private problem process product program project prompt public pull push put python " +
      "question quick quiet quite " +
      "race radio rain raise ran range rate rather reach read readme ready real really reason receive recent record red release remain remember remove repeat replace reply report repo rest result return retype right ring rise road rock role room root round row rule run running rust " +
      "safe said same save saw say school screen script sea search second secret section security see seem seen select self send sense sent sentence separate serve server service set seven several share she ship short should show side sign simple since single sit site six size sleep slow small smart smile snow so social soft software some someone something sometimes soon sorry sort sound source south space speak special speed spell spend spent split spot spring square ssh stand star start state stay step still stop store story straight strange street strong structure study stuff style such sudo suggest summer sun super support sure surface switch system " +
      "table take talk tall tap task team tech tell ten term terminal test text than thank thanks that the their them then there these they thing think third this those though thought three through throw thus time tiny tip title to today together told tomorrow too took tool top total touch toward town track trade train tree trigger trip true trust try turn two type typing " +
      "ubuntu ui under understand undo unit unix unless until up update upon url us usb use used user using usual usually " +
      "value var version very via video view visit voice " +
      "wait walk wall want war warm was wash watch water way we wear weather web website week weight well went were west what whatever when where whether which while white who whole whom whose why wide wife will win wind window windows winter wish with within without woman women won wonder wood word words work working works world worry worse worst worth would write writing written wrong wrote " +
      "yeah year years yellow yes yesterday yet you young your yours yourself zero zip"
    ).split(" ")
  );

  // Common everyday Hebrew words (exact Unicode Hebrew — tested after SI-1452 mapping)
  const HE_WORDS = new Set(
    (
      "אבל אביב או אוהב אוהבת אוכל אולי אומר אומרת אופליין אוטומטי אוטומטית אות אותו אותה אותי אותך אותנו אז אח אחד אחלה אחרי אחת אי אימייל אין איפה איך איתי איתך איתו איתה אל אלה אלוף אם אמא אמצע אנגלית אנא אנחנו אני אנשים אפילו אפליקציה אפשר ארבע ארץ אש אתה את אתם אתן אתמול " +
      "בא בוא בואי בודק בודקת בדיקה בוקר בחור בטח בטוח בי בין בית בך בכל בכלל בלי במקום במיוחד בנו בסדר בעד בעיה בעצם בבקשה בקיצור בקשה ברור בריאות בשביל בת " +
      "גבוה גדול גוגל גם גרסה " +
      "דבר דברים דוגמה דפדפן דקה דרך " +
      "האמת הבא הבאה הדגמה הוא הורדה היא היום הייתי היה הייתה היכרות הכל הלו הולך הולכת הם הן הנה הסרה הפעלה הרבה הרשאה השהיה התחלה התקנה התראה " +
      "וואו " +
      "זאת זה זוג זמן " +
      "חבל חבר חברה חברים חג חדש חודש חוזר חכם חלון חינם חינמי חם חמש חושב חושבת חצי חשבון חשוב " +
      "טוב טובה טלפון טקסט " +
      "יאללה יום יופי יותר יחד יכול יכולה יודע יודעת ילד ילדים ימין ירושלים יש ישן ישראל " +
      "כאן כבד כבר כדאי כולם כותב כותבת כי כיף כך כל כלום כלי כמה כמו כמובן כן כסף כרגיל " +
      "לא לאן לבד לגמרי לה להוריד להחליף להשתמש להם להמשיך להפסיק להתראות לו לוקח לי ליד לילה לך למה למרות לנו לפחות לפני לפי לקנות לשלוח לשמור לתקן " +
      "מאוד מאמין מאמינה מגניב מדבר מדברת מה מהיר מדהים מוביל מוכן מושלם מותר מוזיקה מחכה מחליף מחר מחשב מיד מיוחד מייל מילה מילים מים מי מישהו מלך ממש ממך ממנו ממנה ממני מנסה מסך מעולה מעל מעניין מפעיל מצוין מערכת מקום מקומי מקלדת מקליד מקלידה מרגיש מרחוק משהו מתוקן מתקן מתי " +
      "נדבר נהדר נושא נותן נכון ניסיון נכנס נסו נפלא נצא נקודה נראה נשמע נתראה " +
      "סבבה סגור סוף סליחה סרט ספר " +
      "עבודה עובד עובדת עובדים עברית עד עדכון עוד עולם עומד עושה עושים עזרה עניין עכשיו על עלי עליו עליה עליך עליי עם ערב עשר " +
      "פגישה פה פשוט פצצה פרטיות פרטי פתאום פתוח פתרון פעם פעמיים " +
      "צד צריך צריכה " +
      "קבל קובץ קוד קודם קונה קטן קישור קל קפה קצת קצר קשה " +
      "ראש ראשון רבה רגע רגיל רואה רוצה רעיון רק רשת " +
      "שאלה שבוע שובר שבת שגיאה שום שומר שומע שומעת שוב שורה שיחה שיר שירות שכחתי של שלו שלה שלהם שלי שלך שלנו שלום שלוש שם שמח שמחה שמאל שנה שניים שתיים שעה שפה שפות " +
      "תודה תוכנה תחילה תחת תיקון תיקייה תכלס תל תמיד תמונה תשובה"
    ).split(" ")
  );

  // Common everyday Russian words (exact Unicode Cyrillic — tested after ЙЦУКЕН mapping)
  const RU_WORDS = new Set(
    (
      "автоматически английский бесплатно безопасность быстро будет было быть " +
      "вечер вижу вопрос время все всё всегда вчера где гитхаб город готово " +
      "да давай дела день добрый доброе дом друг друзья думаю " +
      "есть еще ещё ждет ждёт жизнь забыл забыла завтра закрыть здесь знаю " +
      "идея извини или исправить как клавиатура класс книга когда код компьютер конечно кофе круто кто " +
      "линукс локально люблю люди мало макос мир много можно мышь " +
      "набрал набрала написать нет нормально ноутбук нравится нужно " +
      "обновить окно онлайн опечатка открыть отлично офлайн оффлайн очень ошибка " +
      "папка переключить письмо пожалуйста пока понять понятно помощь посмотреть попробовать потом почему привет приватность проверка программа просто прости проект " +
      "работа работает раскладка русский " +
      "сайт сейчас сегодня сказать скачать слово слова случайно слышу сообщение спасибо сохранить страна супер " +
      "там текст телефон тест тоже тут " +
      "удалить уже установить утро " +
      "файл фильм хорошо хочу чай чат человек что это"
    ).split(" ")
  );

  // Single-letter Hebrew proclitic prefixes (ב, ה, ו, כ, ל, מ, ש)
  const HE_PREFIXES = new Set(["ב", "ה", "ו", "כ", "ל", "מ", "ש"]);
  const HE_NON_FINAL_SOFIT = /[ךםןףץ](?=[\u05D0-\u05EA])/;
  const HAS_HEBREW = /[\u05D0-\u05EA]/;
  const HAS_CYRILLIC = /[а-яА-ЯёЁ]/;
  const HAS_LATIN = /[a-zA-Z]/;

  // Boundary characters that trigger end-of-word fixes (preserving the typed character)
  const BOUNDARY_CHARS = new Set([" ", "\n", ".", "!", "?", ",", ";", ":"]);
  // Punctuation keys on US QWERTY that are Hebrew letters on SI-1452 (ת, ץ, ף)
  // and Russian letters on ЙЦУКЕН (б, ю, ж)
  const EN_TO_HE_PUNCT_KEYS = new Set([",", ".", ";"]);
  const EN_TO_RU_PUNCT_KEYS = new Set([",", ".", ";", ":"]);

  // Contraction prefixes (with trailing apostrophe) so HE->EN doesn't split on ',' before the final letter(s)
  const HE_EN_CONTRACTION_PREFIXES = new Set([
    "aren'",
    "can'",
    "couldn'",
    "didn'",
    "doesn'",
    "don'",
    "hasn'",
    "haven'",
    "isn'",
    "shouldn'",
    "they'",
    "wasn'",
    "weren'",
    "won'",
    "wouldn'",
    "you'",
  ]);

  // Precomputed Hebrew word/prefix set to avoid splitting words containing ת/ץ/ף (, . ;)
  const HE_WORD_PREFIXES = new Set();
  for (const w of HE_WORDS) {
    for (let i = 1; i <= w.length; i++) {
      HE_WORD_PREFIXES.add(w.slice(0, i));
    }
  }

  // Precomputed Russian word/prefix set to avoid splitting words containing б/ю/ж (, . ;)
  const RU_WORD_PREFIXES = new Set();
  for (const w of RU_WORDS) {
    for (let i = 1; i <= w.length; i++) {
      RU_WORD_PREFIXES.add(w.slice(0, i));
    }
  }

  // Unambiguous curated demo words that auto-switch live mid-word (zero English/Hebrew/Russian prefix collisions)
  const MID_WORD_HE_TARGETS = new Set([
    "שלום",
    "תודה",
    "בוקר",
    "מעולה",
    "סבבה",
    "בבקשה",
    "עברית",
    "אנגלית",
    "מקלדת",
    "בסדר",
    "אחלה",
    "מצוין",
    "לילה",
    "שבוע",
    "חברים",
    "איפה",
    "עכשיו",
    "שכחתי",
    "סליחה",
    "נתראה",
    "להתראות",
    "מושלם",
    "מעניין",
    "אופליין",
    "בדיקה",
  ]);

  const MID_WORD_RU_TARGETS = new Set([
    "привет",
    "хорошо",
    "спасибо",
    "пожалуйста",
    "доброе",
    "добрый",
    "работает",
    "программа",
    "клавиатура",
    "раскладка",
    "отлично",
    "приватность",
    "сегодня",
    "завтра",
    "понятно",
    "конечно",
    "нормально",
    "сообщение",
    "компьютер",
    "проверка",
    "русский",
    "английский",
    "локально",
    "автоматически",
    "бесплатно",
  ]);

  const MID_WORD_EN_TARGETS = new Set([
    "hello",
    "world",
    "thanks",
    "please",
    "english",
    "hebrew",
    "keyboard",
    "retype",
    "linux",
    "macos",
    "windows",
    "github",
    "coffee",
    "sorry",
    "morning",
    "tomorrow",
    "because",
    "computer",
    "python",
    "google",
    "offline",
    "typing",
    "layout",
  ]);

  function mapEnToHe(str) {
    let out = "";
    for (const ch of str) {
      const lower = ch.toLowerCase();
      if (Object.prototype.hasOwnProperty.call(EN_TO_HE, lower)) {
        out += EN_TO_HE[lower];
      } else {
        return null;
      }
    }
    return out;
  }

  function mapHeToEn(str) {
    let out = "";
    for (const ch of str) {
      if (Object.prototype.hasOwnProperty.call(HE_TO_EN, ch)) {
        out += HE_TO_EN[ch];
      } else {
        return null;
      }
    }
    return out;
  }

  function mapEnToRu(str) {
    let out = "";
    for (const ch of str) {
      if (Object.prototype.hasOwnProperty.call(EN_TO_RU, ch)) {
        out += EN_TO_RU[ch];
      } else {
        const lower = ch.toLowerCase();
        if (lower !== ch && Object.prototype.hasOwnProperty.call(EN_TO_RU, lower)) {
          out += EN_TO_RU[lower].toUpperCase();
        } else {
          return null;
        }
      }
    }
    return out;
  }

  function mapRuToEn(str) {
    let out = "";
    for (const ch of str) {
      const lower = ch.toLowerCase();
      if (Object.prototype.hasOwnProperty.call(RU_TO_EN, lower)) {
        const mapped = RU_TO_EN[lower];
        out += ch !== lower ? mapped.toUpperCase() : mapped;
      } else {
        return null;
      }
    }
    return out;
  }

  function isKnownRussianWord(word) {
    if (!word || !HAS_CYRILLIC.test(word)) return false;
    return RU_WORDS.has(word.toLowerCase());
  }

  function isKnownRussianWordOrPrefix(word) {
    if (!word || !HAS_CYRILLIC.test(word)) return false;
    return RU_WORD_PREFIXES.has(word.toLowerCase());
  }

  function isLowerOrTitleRussian(word) {
    if (!word) return false;
    const lower = word.toLowerCase();
    return word === lower || word === lower[0].toUpperCase() + lower.slice(1);
  }

  function isKnownHebrewWord(word) {
    if (!word || !HAS_HEBREW.test(word)) return false;
    if (HE_NON_FINAL_SOFIT.test(word)) return false;
    if (HE_WORDS.has(word)) return true;
    if (word.length >= 3 && HE_PREFIXES.has(word[0]) && HE_WORDS.has(word.slice(1))) {
      return true;
    }
    if (
      word.length >= 4 &&
      HE_PREFIXES.has(word[0]) &&
      HE_PREFIXES.has(word[1]) &&
      HE_WORDS.has(word.slice(2))
    ) {
      return true;
    }
    return false;
  }

  function isKnownHebrewWordOrPrefix(word) {
    if (!word || !HAS_HEBREW.test(word)) return false;
    if (HE_NON_FINAL_SOFIT.test(word)) return false;
    if (HE_WORD_PREFIXES.has(word)) return true;
    if (word.length >= 2 && HE_PREFIXES.has(word[0]) && HE_WORD_PREFIXES.has(word.slice(1))) {
      return true;
    }
    if (
      word.length >= 3 &&
      HE_PREFIXES.has(word[0]) &&
      HE_PREFIXES.has(word[1]) &&
      HE_WORD_PREFIXES.has(word.slice(2))
    ) {
      return true;
    }
    return false;
  }

  function isAtTokenEnd(value, cursorPos) {
    if (cursorPos >= value.length) return true;
    return BOUNDARY_CHARS.has(value[cursorPos]);
  }

  function preserveCase(src, replacement) {
    if (!src || !replacement) return replacement;
    if (src.length > 1 && src === src.toUpperCase() && src !== src.toLowerCase()) {
      return replacement.toUpperCase();
    }
    if (src[0] === src[0].toUpperCase() && src[0] !== src[0].toLowerCase()) {
      return replacement[0].toUpperCase() + replacement.slice(1);
    }
    return replacement;
  }

  function isProtectedCodeOrSymbol(token) {
    if (!token || token.length < 2) return true;
    // Digits, underscores, URLs, emails, flags, code punctuation
    if (/[0-9_@#$%^&*=+()[\]{}<>\\|~]/.test(token)) return true;
    if (token.includes("://") || token.startsWith("--") || token.startsWith("./")) return true;
    // camelCase or PascalCase code identifiers (e.g. userId, myFunc)
    if (/[a-z][A-Z]/.test(token)) return true;
    // Short ALL_CAPS acronyms (API, CSS, MIT, URL, HTTP) unless it's a known typo like TEH
    if (
      token.length >= 2 &&
      token === token.toUpperCase() &&
      token !== token.toLowerCase() &&
      !Object.prototype.hasOwnProperty.call(EN_TYPOS, token.toLowerCase())
    ) {
      return true;
    }
    return false;
  }

  function stripOuterPunct(token) {
    const leadMatch = token.match(/^["'([{<]+/);
    const lead = leadMatch ? leadMatch[0] : "";
    let rest = token.slice(lead.length);
    const trailMatch = rest.match(/[!?.,:;"')\]}>]+$/);
    const trail = trailMatch ? trailMatch[0] : "";
    const core = rest.slice(0, rest.length - trail.length);
    return { lead, core, trail };
  }

  function convertToken(rawToken, prevWord) {
    if (!rawToken) return null;

    const prevLower = (prevWord || "").toLowerCase();

    // 0. Check whole-token EN->RU before bracket protection (handles [, ], {, }, `, ;, ', ,, . like [jhjij -> хорошо, cgfcb,j -> спасибо, ghbdtn/ -> привет.)
    if (
      !HAS_HEBREW.test(rawToken) &&
      !HAS_CYRILLIC.test(rawToken) &&
      HAS_LATIN.test(rawToken) &&
      !/[0-9_@#$%^&*=+()\\|]/.test(rawToken) &&
      !rawToken.includes("://") &&
      !rawToken.startsWith("--") &&
      !rawToken.startsWith("./")
    ) {
      if (rawToken.endsWith("/") && rawToken.length >= 3) {
        const ruBase = mapEnToRu(rawToken.slice(0, -1));
        if (ruBase && isLowerOrTitleRussian(ruBase) && isKnownRussianWord(ruBase)) {
          return {
            replacement: ruBase + ".",
            kind: "switch",
            fromLayout: "EN",
            toLayout: "RU",
            badge: "EN→RU · local",
          };
        }
      }
      if (/[[{}\];:'",.`~<>]/.test(rawToken)) {
        const ruFull = mapEnToRu(rawToken);
        if (ruFull && isLowerOrTitleRussian(ruFull) && isKnownRussianWord(ruFull)) {
          return {
            replacement: ruFull,
            kind: "switch",
            fromLayout: "EN",
            toLayout: "RU",
            badge: "EN→RU · local",
          };
        }
      }
    }

    if (isProtectedCodeOrSymbol(rawToken)) return null;

    // 1. Check whole-token EN->HE first (handles layout-key punctuation like t,v -> אתה, ,usv/ -> תודה.)
    if (!HAS_HEBREW.test(rawToken) && !HAS_CYRILLIC.test(rawToken) && HAS_LATIN.test(rawToken)) {
      const lowerRaw = rawToken.toLowerCase();
      // If whole token has trailing slash (Hebrew period) like ",usv/"
      if (lowerRaw.endsWith("/") && lowerRaw.length >= 3) {
        const heBase = mapEnToHe(lowerRaw.slice(0, -1));
        if (heBase && isKnownHebrewWord(heBase)) {
          return {
            replacement: heBase + ".",
            kind: "switch",
            fromLayout: "EN",
            toLayout: "HE",
            badge: "EN→HE · local",
          };
        }
      }

      // Try full token EN->HE if it contains Hebrew-key punctuation (, . ; ') inside/around it
      if (/[,.;']/.test(lowerRaw)) {
        const heFull = mapEnToHe(lowerRaw);
        if (heFull && isKnownHebrewWord(heFull)) {
          return {
            replacement: heFull,
            kind: "switch",
            fromLayout: "EN",
            toLayout: "HE",
            badge: "EN→HE · local",
          };
        }
      }
    }

    // 2. Check whole-token RU->EN (handles руддщ -> hello, цщкдв -> world, вщтэе -> don't)
    if (HAS_CYRILLIC.test(rawToken) && !isKnownRussianWord(rawToken)) {
      const enFull = mapRuToEn(rawToken);
      if (enFull && /^[a-zA-Z]+(?:'[a-zA-Z]+)?$/.test(enFull)) {
        const enLower = enFull.toLowerCase();
        if (EN_WORDS.has(enLower)) {
          return {
            replacement: preserveCase(enFull, enLower),
            kind: "switch",
            fromLayout: "RU",
            toLayout: "EN",
            badge: "RU→EN · local",
          };
        }
        if (Object.prototype.hasOwnProperty.call(EN_TYPOS, enLower)) {
          return {
            replacement: preserveCase(enFull, EN_TYPOS[enLower]),
            kind: "switch",
            fromLayout: "RU",
            toLayout: "EN",
            badge: "RU→EN · local",
          };
        }
      }
    }

    // 2. Check whole-token HE->EN first (handles ׳םרךג -> world, 'םרךג -> world, ,usv etc.)
    if (HAS_HEBREW.test(rawToken)) {
      if (!isKnownHebrewWord(rawToken)) {
        const enFull = mapHeToEn(rawToken);
        if (enFull && /^[a-z]+(?:'[a-z]+)?$/.test(enFull)) {
          const enLower = enFull.toLowerCase();
          if (EN_WORDS.has(enLower)) {
            return {
              replacement: enLower,
              kind: "switch",
              fromLayout: "HE",
              toLayout: "EN",
              badge: "HE→EN · local",
            };
          }
          if (Object.prototype.hasOwnProperty.call(EN_TYPOS, enLower)) {
            return {
              replacement: EN_TYPOS[enLower],
              kind: "switch",
              fromLayout: "HE",
              toLayout: "EN",
              badge: "HE→EN · local",
            };
          }
          // Non-final Hebrew sofit is impossible in Hebrew; accept plausible English vowel-bearing words
          if (HE_NON_FINAL_SOFIT.test(rawToken) && enLower.length >= 3 && /[aeiouy]/.test(enLower)) {
            return {
              replacement: enLower,
              kind: "switch",
              fromLayout: "HE",
              toLayout: "EN",
              badge: "HE→EN · local",
            };
          }
        }
      }
    }

    // 3. Strip outer punctuation and inspect the core word
    const { lead, core, trail } = stripOuterPunct(rawToken);
    if (!core || core.length < 2) return null;

    // 3a. Pure ASCII Latin word: English typo fix OR EN->HE wrong-layout
    if (/^[a-zA-Z]+$/.test(core)) {
      const lower = core.toLowerCase();

      // Contextual English slip demo (matches hero Watch animation)
      if (prevLower === "where" && lower === "ware") {
        return {
          replacement: lead + preserveCase(core, "are") + trail,
          kind: "typo",
          fromLayout: "EN",
          toLayout: "EN",
          badge: "context · local",
        };
      }

      // Known safe English typo
      if (Object.prototype.hasOwnProperty.call(EN_TYPOS, lower)) {
        return {
          replacement: lead + preserveCase(core, EN_TYPOS[lower]) + trail,
          kind: "typo",
          fromLayout: "EN",
          toLayout: "EN",
          badge: "typo · local",
        };
      }

      // Protect real English words from ever flipping to Hebrew
      if (EN_WORDS.has(lower)) {
        return null;
      }

      // Wrong-layout EN->HE or EN->RU check (only when lowercase or normal sentence start)
      if (core === lower || core === core[0].toUpperCase() + lower.slice(1)) {
        const heMapped = mapEnToHe(lower);
        if (heMapped && isKnownHebrewWord(heMapped)) {
          return {
            replacement: lead + heMapped + trail,
            kind: "switch",
            fromLayout: "EN",
            toLayout: "HE",
            badge: "EN→HE · local",
          };
        }
        const ruMapped = mapEnToRu(core);
        if (ruMapped && isLowerOrTitleRussian(ruMapped) && isKnownRussianWord(ruMapped)) {
          return {
            replacement: lead + ruMapped + trail,
            kind: "switch",
            fromLayout: "EN",
            toLayout: "RU",
            badge: "EN→RU · local",
          };
        }
      }
      return null;
    }

    // 3b. Cyrillic-containing core word: RU->EN wrong-layout
    if (HAS_CYRILLIC.test(core)) {
      if (isKnownRussianWord(core)) return null;
      const enMapped = mapRuToEn(core);
      if (enMapped && /^[a-zA-Z]+(?:'[a-zA-Z]+)?$/.test(enMapped)) {
        const enLower = enMapped.toLowerCase();
        if (EN_WORDS.has(enLower)) {
          return {
            replacement: lead + preserveCase(enMapped, enLower) + trail,
            kind: "switch",
            fromLayout: "RU",
            toLayout: "EN",
            badge: "RU→EN · local",
          };
        }
        if (Object.prototype.hasOwnProperty.call(EN_TYPOS, enLower)) {
          return {
            replacement: lead + preserveCase(enMapped, EN_TYPOS[enLower]) + trail,
            kind: "switch",
            fromLayout: "RU",
            toLayout: "EN",
            badge: "RU→EN · local",
          };
        }
      }
      return null;
    }

    // 3b. Hebrew-containing core word: HE->EN wrong-layout
    if (HAS_HEBREW.test(core)) {
      if (isKnownHebrewWord(core)) return null;
      const enMapped = mapHeToEn(core);
      if (enMapped && /^[a-z]+(?:'[a-z]+)?$/.test(enMapped)) {
        const enLower = enMapped.toLowerCase();
        if (EN_WORDS.has(enLower)) {
          return {
            replacement: lead + enLower + trail,
            kind: "switch",
            fromLayout: "HE",
            toLayout: "EN",
            badge: "HE→EN · local",
          };
        }
        if (Object.prototype.hasOwnProperty.call(EN_TYPOS, enLower)) {
          return {
            replacement: lead + EN_TYPOS[enLower] + trail,
            kind: "switch",
            fromLayout: "HE",
            toLayout: "EN",
            badge: "HE→EN · local",
          };
        }
        if (HE_NON_FINAL_SOFIT.test(core) && enLower.length >= 3 && /[aeiouy]/.test(enLower)) {
          return {
            replacement: lead + enLower + trail,
            kind: "switch",
            fromLayout: "HE",
            toLayout: "EN",
            badge: "HE→EN · local",
          };
        }
      }
    }

    return null;
  }

  /**
   * Check whether `rawToken` is an unambiguous curated wrong-layout word that can
   * auto-switch live mid-word before Space/Enter/punctuation.
   */
  function convertMidWordToken(rawToken) {
    if (!rawToken || rawToken.length < 4) return null;

    // EN -> RU mid-word before bracket protection (handles [jhjij -> хорошо, cgfcb,j -> спасибо, ghbdtn -> привет)
    if (
      !HAS_HEBREW.test(rawToken) &&
      !HAS_CYRILLIC.test(rawToken) &&
      HAS_LATIN.test(rawToken) &&
      !/[0-9_@#$%^&*=+()\\|]/.test(rawToken) &&
      !rawToken.includes("://") &&
      !rawToken.startsWith("--") &&
      !rawToken.startsWith("./")
    ) {
      const ruDirect = mapEnToRu(rawToken);
      if (
        ruDirect &&
        isLowerOrTitleRussian(ruDirect) &&
        MID_WORD_RU_TARGETS.has(ruDirect.toLowerCase())
      ) {
        return {
          replacement: ruDirect,
          kind: "switch",
          midWord: true,
          fromLayout: "EN",
          toLayout: "RU",
          badge: "mid-word · local",
        };
      }
    }

    if (isProtectedCodeOrSymbol(rawToken)) return null;

    // Strip optional leading double-quote (never single-quote/comma, which are layout letters)
    const leadMatch = rawToken.match(/^"+/);
    const lead = leadMatch ? leadMatch[0] : "";
    const core = rawToken.slice(lead.length);
    if (core.length < 4) return null;

    // EN -> HE or EN -> RU mid-word (e.g. akuo -> שלום, ,usv -> תודה, gcrh, -> עברית, ghbdtn -> привет)
    if (!HAS_HEBREW.test(core) && !HAS_CYRILLIC.test(core) && HAS_LATIN.test(core)) {
      const lower = core.toLowerCase();
      if (core === lower || core === core[0].toUpperCase() + lower.slice(1)) {
        const heMapped = mapEnToHe(lower);
        if (heMapped && MID_WORD_HE_TARGETS.has(heMapped)) {
          return {
            replacement: lead + heMapped,
            kind: "switch",
            midWord: true,
            fromLayout: "EN",
            toLayout: "HE",
            badge: "mid-word · local",
          };
        }
        const ruMapped = mapEnToRu(core);
        if (ruMapped && isLowerOrTitleRussian(ruMapped) && MID_WORD_RU_TARGETS.has(ruMapped.toLowerCase())) {
          return {
            replacement: lead + ruMapped,
            kind: "switch",
            midWord: true,
            fromLayout: "EN",
            toLayout: "RU",
            badge: "mid-word · local",
          };
        }
      }
      return null;
    }

    // RU -> EN mid-word (e.g. руддщ -> hello, цщкдв -> world, куензу -> retype)
    if (HAS_CYRILLIC.test(core) && !isKnownRussianWord(core)) {
      const enMapped = mapRuToEn(core);
      if (enMapped && MID_WORD_EN_TARGETS.has(enMapped.toLowerCase())) {
        return {
          replacement: lead + preserveCase(enMapped, enMapped.toLowerCase()),
          kind: "switch",
          midWord: true,
          fromLayout: "RU",
          toLayout: "EN",
          badge: "mid-word · local",
        };
      }
    }

    // HE -> EN mid-word (e.g. יקךךם -> hello, 'םרךג / ׳םרךג -> world)
    if (HAS_HEBREW.test(core) && !isKnownHebrewWord(core)) {
      const enMapped = mapHeToEn(core);
      if (enMapped && MID_WORD_EN_TARGETS.has(enMapped)) {
        return {
          replacement: lead + enMapped,
          kind: "switch",
          midWord: true,
          fromLayout: "HE",
          toLayout: "EN",
          badge: "mid-word · local",
        };
      }
    }

    return null;
  }

  function buildFix(value, wordStart, cursorPos, from, replacement, boundary, result) {
    const nextValue =
      value.slice(0, wordStart) + replacement + boundary + value.slice(cursorPos);
    const nextCursor = wordStart + replacement.length + boundary.length;
    return {
      beforeValue: value,
      afterValue: nextValue,
      beforeCursor: cursorPos,
      afterCursor: nextCursor,
      from,
      to: replacement,
      kind: result.kind,
      midWord: Boolean(result.midWord),
      fromLayout: result.fromLayout,
      toLayout: result.toLayout,
      badge: result.badge,
    };
  }

  /**
   * Process a textarea/input value at `cursorPos`:
   * 1. On boundary characters (Space, Enter, or . ! ? , ; :), converts the preceding token
   *    while preserving the typed boundary character.
   * 2. Mid-word (before any boundary), auto-switches unambiguous curated wrong-layout demo words.
   */
  function processAtCursor(value, cursorPos, ignoredToken, opts) {
    if (typeof value !== "string" || cursorPos < 2) return null;
    const allowMidWord = !opts || opts.allowMidWord !== false;
    const boundary = value[cursorPos - 1];

    if (BOUNDARY_CHARS.has(boundary)) {
      const beforeBoundary = value.slice(0, cursorPos - 1);
      const wordStart =
        Math.max(beforeBoundary.lastIndexOf(" "), beforeBoundary.lastIndexOf("\n")) + 1;
      const rawToken = beforeBoundary.slice(wordStart);
      if (!rawToken) return null;

      // Guard: on EN layout, ',', '.', ';' map to Hebrew letters (ת, ץ, ף) and Russian letters (б, ю, ж).
      // Don't split a Hebrew or Russian word-in-progress like "ch," (בית), "kv," (להתראות), or "cgfcb," (спасибо).
      if (
        (EN_TO_HE_PUNCT_KEYS.has(boundary) || EN_TO_RU_PUNCT_KEYS.has(boundary)) &&
        !HAS_HEBREW.test(rawToken) &&
        !HAS_CYRILLIC.test(rawToken) &&
        HAS_LATIN.test(rawToken)
      ) {
        const combined = rawToken + boundary;
        const heCombined = EN_TO_HE_PUNCT_KEYS.has(boundary)
          ? mapEnToHe(combined.toLowerCase())
          : null;
        const ruCombined = EN_TO_RU_PUNCT_KEYS.has(boundary) ? mapEnToRu(combined) : null;
        const isHePrefix = Boolean(heCombined && isKnownHebrewWordOrPrefix(heCombined));
        const isRuPrefix = Boolean(
          ruCombined && isLowerOrTitleRussian(ruCombined) && isKnownRussianWordOrPrefix(ruCombined)
        );
        if (isHePrefix || isRuPrefix) {
          if (
            allowMidWord &&
            (!ignoredToken || combined !== ignoredToken) &&
            isAtTokenEnd(value, cursorPos)
          ) {
            const mid = convertMidWordToken(combined);
            if (mid && mid.replacement !== combined) {
              return buildFix(value, wordStart, cursorPos, combined, mid.replacement, "", mid);
            }
          }
          return null;
        }
      }

      // Guard: on HE layout, ',' maps to apostrophe '\'' (e.g. ׳םמ,א -> won't).
      if (boundary === "," && HAS_HEBREW.test(rawToken)) {
        const enCombined = mapHeToEn(rawToken + boundary);
        if (enCombined && HE_EN_CONTRACTION_PREFIXES.has(enCombined.toLowerCase())) {
          return null;
        }
      }

      if (ignoredToken && rawToken === ignoredToken) return null;

      // Extract previous word for simple contextual checks (e.g. "where ware")
      const beforePrev = beforeBoundary.slice(0, wordStart).trimEnd();
      const prevStart =
        Math.max(beforePrev.lastIndexOf(" "), beforePrev.lastIndexOf("\n")) + 1;
      const prevWord = beforePrev ? beforePrev.slice(prevStart) : "";

      const result = convertToken(rawToken, prevWord);
      if (!result || result.replacement === rawToken) return null;

      return buildFix(value, wordStart, cursorPos, rawToken, result.replacement, boundary, result);
    }

    if (allowMidWord && isAtTokenEnd(value, cursorPos)) {
      const beforeCursor = value.slice(0, cursorPos);
      const wordStart =
        Math.max(beforeCursor.lastIndexOf(" "), beforeCursor.lastIndexOf("\n")) + 1;
      const rawToken = beforeCursor.slice(wordStart);
      if (!rawToken || rawToken.length < 4) return null;
      if (ignoredToken && rawToken === ignoredToken) return null;

      const mid = convertMidWordToken(rawToken);
      if (!mid || mid.replacement === rawToken) return null;

      return buildFix(value, wordStart, cursorPos, rawToken, mid.replacement, "", mid);
    }

    return null;
  }

  /**
   * Wire up the interactive "Try it" mode inside the hero demo card.
   */
  function attachInteractiveDemo(opts) {
    const input = opts.input;
    const pillEl = opts.pillEl;
    const statusEl = opts.statusEl;
    const traceEl = opts.traceEl;
    const badgeEl = opts.badgeEl;
    const undoBtn = opts.undoBtn;
    const clearBtn = opts.clearBtn;
    const chipBtns = opts.chipBtns || [];
    const copy = opts.copy || {};

    let lastFix = null;
    let ignoredOnce = null;
    let chipTimer = null;

    function setPill(lang, flash) {
      if (!pillEl || !lang) return;
      pillEl.textContent = lang;
      if (flash) {
        pillEl.classList.add("flash");
        setTimeout(() => pillEl.classList.remove("flash"), 220);
      }
    }

    function updateClearVisibility() {
      if (!clearBtn) return;
      clearBtn.hidden = input.value.length === 0;
    }

    function hideUndo() {
      lastFix = null;
      if (undoBtn) undoBtn.hidden = true;
    }

    function resetTrace() {
      hideUndo();
      if (traceEl) traceEl.textContent = copy.idleTrace || "Runs locally in your browser · zero network calls";
      if (badgeEl) badgeEl.style.display = "none";
      if (statusEl) statusEl.textContent = copy.idleStatus || "local sandbox";
      setPill("EN", false);
    }

    function applyFix(fix) {
      input.value = fix.afterValue;
      try {
        input.setSelectionRange(fix.afterCursor, fix.afterCursor);
      } catch {}
      lastFix = fix;
      ignoredOnce = null;

      if (fix.kind === "switch") {
        setPill(fix.toLayout, true);
        if (statusEl) {
          if (fix.midWord) {
            statusEl.textContent =
              fix.toLayout === "HE"
                ? copy.midWordHe || copy.switchedHe || "mid-word → HE"
                : fix.toLayout === "RU"
                ? copy.midWordRu || copy.switchedRu || "mid-word → RU"
                : copy.midWordEn || copy.switchedEn || "mid-word → EN";
          } else {
            statusEl.textContent =
              fix.toLayout === "HE"
                ? copy.switchedHe || "switched → HE"
                : fix.toLayout === "RU"
                ? copy.switchedRu || "switched → RU"
                : copy.switchedEn || "switched → EN";
          }
        }
      } else {
        setPill("EN", false);
        if (statusEl) statusEl.textContent = copy.fixedTypo || "fixed typo";
      }

      if (traceEl) traceEl.textContent = `'${fix.from}' → '${fix.to}'`;
      if (badgeEl) {
        badgeEl.textContent = fix.badge;
        badgeEl.style.display = "inline-block";
      }
      if (undoBtn) undoBtn.hidden = false;
      updateClearVisibility();
    }

    function handleInput(e) {
      updateClearVisibility();
      const pos = input.selectionStart != null ? input.selectionStart : input.value.length;
      const isDeletion = Boolean(
        e && typeof e.inputType === "string" && e.inputType.startsWith("delete")
      );

      // Keep Undo available when a boundary char (e.g. Space or punctuation) immediately follows a mid-word switch
      if (
        lastFix &&
        lastFix.midWord &&
        !isDeletion &&
        pos === lastFix.afterCursor + 1 &&
        input.value.length === lastFix.afterValue.length + 1
      ) {
        const inserted = input.value[pos - 1];
        const expected =
          lastFix.afterValue.slice(0, lastFix.afterCursor) +
          inserted +
          lastFix.afterValue.slice(lastFix.afterCursor);
        if (BOUNDARY_CHARS.has(inserted) && input.value === expected) {
          lastFix = {
            ...lastFix,
            beforeValue:
              lastFix.beforeValue.slice(0, lastFix.beforeCursor) +
              inserted +
              lastFix.beforeValue.slice(lastFix.beforeCursor),
            afterValue: input.value,
            beforeCursor: lastFix.beforeCursor + 1,
            afterCursor: pos,
            midWord: false,
          };
          return;
        }
      }

      if (lastFix && input.value !== lastFix.afterValue) {
        if (undoBtn) undoBtn.hidden = true;
      }

      const fix = processAtCursor(input.value, pos, ignoredOnce, {
        allowMidWord: !isDeletion,
      });
      if (fix) {
        applyFix(fix);
      } else {
        ignoredOnce = null;
      }
    }

    input.addEventListener("input", handleInput);

    if (undoBtn) {
      undoBtn.addEventListener("click", () => {
        if (!lastFix) return;
        const reverted = lastFix;
        input.value = reverted.beforeValue;
        try {
          input.setSelectionRange(reverted.beforeCursor, reverted.beforeCursor);
        } catch {}
        ignoredOnce = reverted.from;
        hideUndo();
        if (statusEl) statusEl.textContent = copy.revertedStatus || "undone";
        if (traceEl) {
          traceEl.textContent = (copy.revertedPrefix || "Undid") + ` '${reverted.to}' → '${reverted.from}'`;
        }
        if (badgeEl) badgeEl.style.display = "none";
        setPill(reverted.fromLayout, false);
        updateClearVisibility();
        input.focus();
      });
    }

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        if (chipTimer) {
          clearTimeout(chipTimer);
          chipTimer = null;
        }
        input.value = "";
        ignoredOnce = null;
        resetTrace();
        updateClearVisibility();
        input.focus();
      });
    }

    function runExampleChip(sample) {
      if (chipTimer) {
        clearTimeout(chipTimer);
        chipTimer = null;
      }
      input.focus();
      const needsSpace =
        input.value.length > 0 && !/\s$/.test(input.value);
      if (needsSpace) {
        input.value += " ";
      }
      const chars = Array.from(sample);
      let idx = 0;

      function step() {
        if (idx >= chars.length) {
          chipTimer = null;
          return;
        }
        input.value += chars[idx++];
        const pos = input.value.length;
        try {
          input.setSelectionRange(pos, pos);
        } catch {}
        handleInput();
        chipTimer = setTimeout(step, 38);
      }

      step();
    }

    chipBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const sample = btn.dataset.sample || "";
        if (sample) runExampleChip(sample);
      });
    });

    resetTrace();
    updateClearVisibility();

    return {
      focus() {
        input.focus();
      },
      reset: resetTrace,
      runSample: runExampleChip,
      stopChip() {
        if (chipTimer) {
          clearTimeout(chipTimer);
          chipTimer = null;
        }
      },
    };
  }

  // Supplemental word lists & helpers used by fixWrongLayoutText() (does not affect convertToken/processAtCursor)
  const FIX_EN_EXTRA = new Set(
    (
      "are brown fox jumps lazy lovely aren't can't couldn't didn't doesn't don't hasn't haven't isn't shouldn't they're wasn't weren't won't wouldn't you're i'm it's that's what's there's he's she's we're let's i've you've we've i'll you'll we'll i'd you'd how's who's " +
      "automatically browser copy fix fixed fixer forget forgot gibberish hebrew keyboard layout meeting message multilingual offline online paragraph paste project russian sentences switch switched typing weather working wrong"
    ).split(" ")
  );

  const FIX_HE_EXTRA = new Set(
    (
      "שלומך שלומכם שלומכן היפוך ג'יבריש רוסית אונליין להדביק מדביק להקליד מקלידים להעתיק לנקות הודעה הודעות משפט משפטים פסקה מתחיל מתחילה תוכן קישורים אימיילים ממשיך שכח שכחה שכחנו שוכחים עוזר עוזרת צריכים רוצים אוהבים שמחים בוחרים לוחצים מועתק אנגלית עברית מקלדת טקסט"
    ).split(" ")
  );

  const FIX_RU_EXTRA = new Set(
    (
      "в и с к о у а я на не но по до за из от об со во ко мы вы ты он она они оно его её их мне тебе нам вам меня тебя нас вас мой моя моё мои твой наш ваш этот эта эти того этого такой такая такие чтобы потому если ведь только даже " +
      "погода делаю работаю читаю пишу понимаю отвечаю встретимся встречи перевести перевод написал написала забыли переключить клавиатуры раскладки раскладке раскладку текста ссылки почта браузере браузер сервер данные скопировать очистить пример примеры иврит программирование хлеб клуб зуб лоб гриб штаб дуб чтоб"
    ).split(" ")
  );

  const RU_SHIFTED_TO_EN = {
    Ё: "~",
    Х: "{",
    Ъ: "}",
    Ж: ":",
    Э: '"',
    Б: "<",
    Ю: ">",
  };

  const HE_FINAL_NON_SOFIT = /[כמנפצ]$/;
  const RU_VOWELS = /[аеёиоуыэюя]/i;
  const RU_IMPOSSIBLE = /(?:^[ьъы]|ъ$|[жш]ы|[чщ][яю]|щк|цщ|ддщ|еуы)/i;
  const EN_GOOD_BIGRAMS = /(?:th|he|in|er|an|re|on|at|en|nd|ti|es|or|te|of|ed|is|it|al|ar|st|to|nt|ng|se|ha|ou|io|le|ve|co|me|de|hi|ri|ro|ic|ne|ea|ra|ce|ll|oo|ee|wo|ld|wh|sh|ch|ck|qu)/i;
  const FIX_MODES = new Set(["auto", "en-to-he", "he-to-en", "en-to-ru", "ru-to-en"]);

  function isFixEnglishWord(word) {
    if (!word) return false;
    const lower = word.toLowerCase();
    return (
      EN_WORDS.has(lower) ||
      FIX_EN_EXTRA.has(lower) ||
      Object.prototype.hasOwnProperty.call(EN_TYPOS, lower)
    );
  }

  function isFixHebrewWord(word) {
    if (!word || !HAS_HEBREW.test(word)) return false;
    if (HE_NON_FINAL_SOFIT.test(word)) return false;
    if (isKnownHebrewWord(word) || FIX_HE_EXTRA.has(word)) return true;
    if (word.length >= 3 && HE_PREFIXES.has(word[0]) && FIX_HE_EXTRA.has(word.slice(1))) {
      return true;
    }
    return false;
  }

  function isFixRussianWord(word) {
    if (!word || !HAS_CYRILLIC.test(word)) return false;
    const lower = word.toLowerCase();
    return RU_WORDS.has(lower) || FIX_RU_EXTRA.has(lower);
  }

  function mapEnToHeLoose(str) {
    let out = "";
    for (const ch of str) {
      const lower = ch.toLowerCase();
      out += Object.prototype.hasOwnProperty.call(EN_TO_HE, lower) ? EN_TO_HE[lower] : ch;
    }
    return out;
  }

  function mapHeToEnLoose(str) {
    let out = "";
    for (const ch of str) {
      out += Object.prototype.hasOwnProperty.call(HE_TO_EN, ch) ? HE_TO_EN[ch] : ch;
    }
    return out;
  }

  function mapEnToRuLoose(str) {
    let out = "";
    for (const ch of str) {
      if (Object.prototype.hasOwnProperty.call(EN_TO_RU, ch)) {
        out += EN_TO_RU[ch];
      } else {
        const lower = ch.toLowerCase();
        if (lower !== ch && Object.prototype.hasOwnProperty.call(EN_TO_RU, lower)) {
          out += EN_TO_RU[lower].toUpperCase();
        } else {
          out += ch;
        }
      }
    }
    return out;
  }

  function mapRuToEnLoose(str) {
    let out = "";
    for (const ch of str) {
      if (Object.prototype.hasOwnProperty.call(RU_SHIFTED_TO_EN, ch)) {
        out += RU_SHIFTED_TO_EN[ch];
      } else {
        const lower = ch.toLowerCase();
        if (Object.prototype.hasOwnProperty.call(RU_TO_EN, lower)) {
          const mapped = RU_TO_EN[lower];
          out += ch !== lower ? mapped.toUpperCase() : mapped;
        } else {
          out += ch;
        }
      }
    }
    return out;
  }

  function isProtectedInFixer(token, strictCode) {
    if (!token) return true;
    const stripped = token.replace(/^[("'[\]{}<>]+|[)"'[\]{}<>.,!?;:]+$/g, "");
    if (!stripped) return true;

    // URLs, emails, handles, hashtags, and pure numbers are always protected
    if (/^(?:https?:\/\/|ftp:\/\/|mailto:|www\.)/i.test(stripped)) return true;
    if (/^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$/.test(stripped)) return true;
    if (/^@[a-zA-Z0-9_.-]+$/.test(stripped)) return true;
    if (/^#[a-zA-Z0-9_\u0590-\u05FF\u0400-\u04FF-]+$/.test(stripped)) return true;
    if (/^[+-]?[$€₪₽£]?\d[\d.,:%/-]*[$€₪₽£]?$/.test(stripped)) return true;
    if (/^v\d+(?:\.\d+)+$/i.test(stripped)) return true;

    if (!strictCode) return false;

    // Code-like identifiers, paths, filenames, domains, flags, and expressions
    if (stripped.includes("_")) return true;
    if (/[a-z][A-Z]/.test(stripped)) return true;
    if (/^--?[a-zA-Z0-9][a-zA-Z0-9-]*$/.test(stripped)) return true;
    if (/^(?:[.~]?\/)?[a-zA-Z0-9_.-]+\/[a-zA-Z0-9_./-]+$/.test(stripped)) return true;
    if (
      /^[a-zA-Z0-9_-]+\.(?:rs|js|mjs|cjs|ts|tsx|jsx|py|go|rb|java|kt|swift|c|cc|cpp|h|hpp|cs|php|html|htm|css|scss|json|jsonc|yaml|yml|toml|xml|md|txt|sh|bash|zsh|sql|env|lock|log|csv|svg|png|jpg|jpeg|gif|webp|pdf|deb|rpm|dmg|exe|zip|tar|gz)$/i.test(
        stripped
      )
    ) {
      return true;
    }
    if (
      /^[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.(?:com|org|net|io|me|dev|app|ai|co|il|ru|gov|edu|xyz|info|biz|uk|de|fr)$/i.test(
        stripped
      )
    ) {
      return true;
    }
    if (/\d/.test(stripped) && /[a-zA-Z\u0590-\u05FF\u0400-\u04FF]/.test(stripped)) return true;
    if (/[=+*&|^%$\\]/.test(stripped)) return true;
    if (/^[a-zA-Z_][a-zA-Z0-9_]*\(.*\)$/.test(stripped)) return true;

    return false;
  }

  function remapTokenForFixer(token, direction) {
    if (!token) return token;

    if (direction === "en-to-he") {
      if (HAS_HEBREW.test(token) || HAS_CYRILLIC.test(token)) return token;
      const leadMatch = token.match(/^[("[{<!?:\-–—…]+/);
      const lead = leadMatch ? leadMatch[0] : "";
      let rest = token.slice(lead.length);
      const trailMatch = rest.match(/(?:\.{2,}|[)\]}>!?:\-–—…]+)+$/);
      const trail = trailMatch ? trailMatch[0] : "";
      let core = rest.slice(0, rest.length - trail.length);
      if (!core) return token;

      // Preserve balanced single quotes around a word ('akuo' -> 'שלום') or leading quote ('akuo)
      let innerLead = "";
      let innerTrail = "";
      if (core.length >= 2 && core[0] === "'" && core[core.length - 1] === "'") {
        innerLead = "'";
        innerTrail = "'";
        core = core.slice(1, -1);
      } else if (core.length >= 2 && core[0] === "'") {
        innerLead = "'";
        core = core.slice(1);
      }

      if (!HAS_LATIN.test(core) && !/[,.;'`/]/.test(core)) return token;

      // Smart trailing comma/period/semicolon: preserve real punctuation when mapping to ת/ץ/ף creates invalid sofit or loses a known word
      if (core.length >= 2 && /[,.;]$/.test(core)) {
        const lastCh = core[core.length - 1];
        const base = core.slice(0, -1);
        const fullHe = mapEnToHeLoose(core);
        const baseHe = mapEnToHeLoose(base);
        const invalidFull = HE_NON_FINAL_SOFIT.test(fullHe);
        const baseKnownFullNot = !isFixHebrewWord(fullHe) && isFixHebrewWord(baseHe);
        if (invalidFull || baseKnownFullNot) {
          return lead + innerLead + baseHe + lastCh + innerTrail + trail;
        }
      }

      return lead + innerLead + mapEnToHeLoose(core) + innerTrail + trail;
    }

    if (direction === "he-to-en") {
      if (!HAS_HEBREW.test(token)) return token;
      const leadMatch = token.match(/^[("[{<!?:\-–—…]+/);
      const lead = leadMatch ? leadMatch[0] : "";
      let rest = token.slice(lead.length);
      const trailMatch = rest.match(/(?:\.{2,}|[)\]}>!?:\-–—…]+)+$/);
      const trail = trailMatch ? trailMatch[0] : "";
      let core = rest.slice(0, rest.length - trail.length);
      if (!core || !HAS_HEBREW.test(core)) return token;

      // Balanced ASCII single quotes ('יקךךם' -> 'hello')
      let innerLead = "";
      let innerTrail = "";
      if (core.length >= 3 && core[0] === "'" && core[core.length - 1] === "'") {
        const innerMapped = mapHeToEnLoose(core.slice(1, -1));
        if (isFixEnglishWord(innerMapped)) {
          return lead + "'" + innerMapped + "'" + trail;
        }
      }

      // Trailing ASCII punctuation (, . ;) attached to a Hebrew-typed English word (e.g. יקךךם, -> hello,)
      if (core.length >= 2 && /[,.;]$/.test(core)) {
        const lastCh = core[core.length - 1];
        const base = core.slice(0, -1);
        const baseEn = mapHeToEnLoose(base);
        const fullEn = mapHeToEnLoose(core);
        if (!isFixEnglishWord(fullEn)) {
          return lead + innerLead + baseEn + lastCh + innerTrail + trail;
        }
      }

      return lead + innerLead + mapHeToEnLoose(core) + innerTrail + trail;
    }

    if (direction === "en-to-ru") {
      if (HAS_CYRILLIC.test(token) || HAS_HEBREW.test(token)) return token;
      const leadMatch = token.match(/^[(!?\-–—…]+/);
      const lead = leadMatch ? leadMatch[0] : "";
      let rest = token.slice(lead.length);
      const trailMatch = rest.match(/(?:\.{2,}|[)!?\-–—…]+)+$/);
      const trail = trailMatch ? trailMatch[0] : "";
      let core = rest.slice(0, rest.length - trail.length);
      if (!core) return token;

      // Balanced quotes/brackets wrapping a known Russian word ("ghbdtn" -> "привет", [ghbdtn] -> [привет])
      let innerLead = "";
      let innerTrail = "";
      const pairs = [
        ['"', '"'],
        ["'", "'"],
        ["[", "]"],
        ["{", "}"],
      ];
      for (const [open, close] of pairs) {
        if (core.length >= 3 && core[0] === open && core[core.length - 1] === close) {
          const innerMapped = mapEnToRuLoose(core.slice(1, -1));
          const fullMapped = mapEnToRuLoose(core);
          if (!isFixRussianWord(fullMapped) && (isFixRussianWord(innerMapped) || open === '"')) {
            innerLead = open;
            innerTrail = close;
            core = core.slice(1, -1);
            break;
          }
        }
      }

      if (!HAS_LATIN.test(core) && !/[[{}\];:'",.`~<>\/]/.test(core)) return token;

      // Smart trailing punctuation (, . ; : ' ") vs Russian letter (б ю ж э)
      if (core.length >= 2 && /[,.;:'"]$/.test(core)) {
        const lastCh = core[core.length - 1];
        const base = core.slice(0, -1);
        const fullRu = mapEnToRuLoose(core);
        const baseRu = mapEnToRuLoose(base);
        if (isFixRussianWord(fullRu)) {
          return lead + innerLead + fullRu + innerTrail + trail;
        }
        if (isFixRussianWord(baseRu)) {
          return lead + innerLead + baseRu + lastCh + innerTrail + trail;
        }
        if (lastCh === "." && /[аяеуоиьлнрбвм]ю$/i.test(fullRu) && !RU_IMPOSSIBLE.test(fullRu)) {
          return lead + innerLead + fullRu + innerTrail + trail;
        }
        if (lastCh === "," || lastCh === ":" || lastCh === ";" || lastCh === ".") {
          return lead + innerLead + baseRu + lastCh + innerTrail + trail;
        }
      }

      return lead + innerLead + mapEnToRuLoose(core) + innerTrail + trail;
    }

    if (direction === "ru-to-en") {
      if (!HAS_CYRILLIC.test(token)) return token;
      const leadMatch = token.match(/^[("[\]{}<>!?.,;:\-–—…]+/);
      const lead = leadMatch ? leadMatch[0] : "";
      let rest = token.slice(lead.length);
      const trailMatch = rest.match(/[)"[\]{}<>!?.,;:\-–—…]+$/);
      const trail = trailMatch ? trailMatch[0] : "";
      const core = rest.slice(0, rest.length - trail.length);
      if (!core || !HAS_CYRILLIC.test(core)) return token;

      return lead + mapRuToEnLoose(core) + trail;
    }

    return token;
  }

  function stripCoreForScore(token) {
    return token.replace(/^[("'[\]{}<>!?.,;:\-–—…]+|[)"'[\]{}<>!?.,;:\-–—…]+$/g, "");
  }

  function getLayoutPunctFlags(tok) {
    const unwrapped = tok.replace(
      /^(?:\((.+)\)|\[(.+)\]|\{(.+)\}|"(.+)"|'(.+)')$/,
      "$1$2$3$4$5"
    );
    return {
      hasInternalHePunct: /(?:^[,.;]|[\w][,.;][\w]|[\w]\/$)/.test(unwrapped),
      hasInternalRuPunct: /(?:^[[{`~"']|[\w][[\]{};:'",.`~<>][\w]|[\w][[\]{}]$)/.test(
        unwrapped
      ),
    };
  }

  function isAllCapsWord(core) {
    return core.length >= 2 && core === core.toUpperCase() && core !== core.toLowerCase();
  }

  function isStrongLatinWrongLayout(core, targetCore, hasPunct, targets) {
    return (
      hasPunct ||
      targets.has(targetCore) ||
      (core.length >= 4 && !/[aeiouy]/i.test(core))
    );
  }

  function extractMappedEnCore(tok, dir) {
    const remapped = remapTokenForFixer(tok, dir);
    const leadLen = (tok.match(/^[("[{<!?.,;:\-–—…]+/) || [""])[0].length;
    const rest = tok.slice(leadLen);
    const trailLen = (rest.match(/[)\]}>!?.,;:\-–—…]+$/) || [""])[0].length;
    const inner = remapped.slice(leadLen, remapped.length - trailLen);
    const clean = inner.replace(/^["'[\]]+|["'[\]]+$/g, "");
    return { remapped, clean };
  }

  function scoreEnglishWord(word) {
    if (!word) return 0;
    const clean = word.replace(/^'+|'+$/g, "");
    if (!clean) return 0;
    if (isFixEnglishWord(clean)) return 4;
    if (!/^[a-zA-Z]+(?:'[a-zA-Z]+)?$/.test(clean)) return -2;
    const lower = clean.toLowerCase();
    if (lower.length >= 2 && /[aeiouy]/.test(lower) && EN_GOOD_BIGRAMS.test(lower)) {
      return 0.8;
    }
    return /[aeiouy]/.test(lower) ? 0.2 : -1;
  }

  function detectFixDirection(tokens, preferredLang) {
    const analyzable = tokens.filter((t) => t && !isProtectedInFixer(t, true));
    if (analyzable.length === 0) return "none";

    const heTokens = analyzable.filter((t) => HAS_HEBREW.test(t));
    const ruTokens = analyzable.filter((t) => HAS_CYRILLIC.test(t));
    const latinTokens = analyzable.filter(
      (t) => !HAS_HEBREW.test(t) && !HAS_CYRILLIC.test(t) && HAS_LATIN.test(t)
    );

    // 1. Evaluate Hebrew -> English if Hebrew script is present
    let heToEnDelta = 0;
    let heToEnStrong = false;
    if (heTokens.length > 0) {
      let origHe = 0;
      let convEn = 0;
      for (const tok of heTokens) {
        const core = stripCoreForScore(tok);
        if (isFixHebrewWord(core)) {
          origHe += 3.5;
        } else if (HE_NON_FINAL_SOFIT.test(core)) {
          origHe -= 2.5;
        } else if (HAS_HEBREW.test(core) && !/[/'׳,]/.test(core)) {
          origHe += 0.5;
        }

        const { clean: enCore } = extractMappedEnCore(tok, "he-to-en");
        const enScore = scoreEnglishWord(enCore);
        convEn += enScore;
        if (isFixEnglishWord(enCore)) {
          heToEnStrong = true;
        }
        if (
          HE_NON_FINAL_SOFIT.test(core) &&
          /^[a-zA-Z]+(?:'[a-zA-Z]+)?$/.test(enCore) &&
          /[aeiouy]/i.test(enCore)
        ) {
          convEn += 1.5;
          heToEnStrong = true;
        }
      }
      heToEnDelta = convEn - origHe;
    }

    // 2. Evaluate Russian -> English if Cyrillic script is present
    let ruToEnDelta = 0;
    let ruToEnStrong = false;
    if (ruTokens.length > 0) {
      let origRu = 0;
      let convEn = 0;
      for (const tok of ruTokens) {
        const core = stripCoreForScore(tok);
        if (isFixRussianWord(core)) {
          origRu += 3.5;
        } else if (RU_IMPOSSIBLE.test(core)) {
          origRu -= 2.5;
        } else if (HAS_CYRILLIC.test(core) && RU_VOWELS.test(core)) {
          origRu += 0.6;
        }

        const { clean: enCore } = extractMappedEnCore(tok, "ru-to-en");
        const enScore = scoreEnglishWord(enCore);
        convEn += enScore;
        if (isFixEnglishWord(enCore)) {
          ruToEnStrong = true;
        }
        if (RU_IMPOSSIBLE.test(core) && enScore > 0) {
          convEn += 1.5;
          ruToEnStrong = true;
        }
      }
      ruToEnDelta = convEn - origRu;
    }

    // 3. Evaluate Latin -> stay-EN vs EN->HE vs EN->RU
    let latinBestDir = "none";
    let latinBestDelta = 0;
    if (latinTokens.length > 0) {
      let stayEn = 0;
      let scoreHe = 0;
      let scoreRu = 0;
      let heMatches = 0;
      let ruMatches = 0;
      let heStrongMatches = 0;
      let ruStrongMatches = 0;
      let hePunctSignals = 0;
      let ruPunctSignals = 0;

      for (const tok of latinTokens) {
        const core = stripCoreForScore(tok);
        const { hasInternalHePunct, hasInternalRuPunct } = getLayoutPunctFlags(tok);

        // Score keeping as English
        if (isFixEnglishWord(core) && !hasInternalHePunct && !hasInternalRuPunct) {
          stayEn += 4;
        } else if (
          /^[a-zA-Z]+(?:'[a-zA-Z]+)?$/.test(core) &&
          !hasInternalHePunct &&
          !hasInternalRuPunct
        ) {
          stayEn += scoreEnglishWord(core);
        } else {
          stayEn -= 1.5;
        }

        // Score EN -> HE
        const heTok = remapTokenForFixer(tok, "en-to-he");
        const heCore = stripCoreForScore(heTok);
        if (HAS_HEBREW.test(heCore)) {
          if (HE_NON_FINAL_SOFIT.test(heCore)) {
            scoreHe -= 3;
          } else if (isFixHebrewWord(heCore)) {
            scoreHe += 4;
            heMatches += 1;
            if (hasInternalHePunct) hePunctSignals += 1;
            if (isStrongLatinWrongLayout(core, heCore, hasInternalHePunct, MID_WORD_HE_TARGETS)) {
              heStrongMatches += 1;
            }
          } else {
            let localHe = 0.4;
            if (HE_FINAL_NON_SOFIT.test(heCore)) localHe -= 1.5;
            if (/[a-zA-Z]/.test(heCore)) localHe -= 2;
            if (hasInternalHePunct && !HE_FINAL_NON_SOFIT.test(heCore)) {
              localHe += 1.2;
              hePunctSignals += 1;
            }
            scoreHe += localHe;
          }
        } else {
          scoreHe -= 1;
        }

        // Score EN -> RU
        const ruTok = remapTokenForFixer(tok, "en-to-ru");
        const ruCore = stripCoreForScore(ruTok);
        if (HAS_CYRILLIC.test(ruCore)) {
          if (isFixRussianWord(ruCore)) {
            scoreRu += 4;
            ruMatches += 1;
            if (hasInternalRuPunct) ruPunctSignals += 1;
            if (
              isStrongLatinWrongLayout(
                core,
                ruCore.toLowerCase(),
                hasInternalRuPunct,
                MID_WORD_RU_TARGETS
              )
            ) {
              ruStrongMatches += 1;
            }
          } else if (RU_IMPOSSIBLE.test(ruCore) || (ruCore.length >= 3 && !RU_VOWELS.test(ruCore))) {
            scoreRu -= 2.5;
          } else {
            let localRu = RU_VOWELS.test(ruCore) ? 0.6 : -0.5;
            if (/[a-zA-Z]/.test(ruCore)) localRu -= 2;
            if (hasInternalRuPunct && RU_VOWELS.test(ruCore)) {
              localRu += 1.5;
              ruPunctSignals += 1;
            }
            scoreRu += localRu;
          }
        } else {
          scoreRu -= 1;
        }
      }

      const heSignal =
        latinTokens.length >= 2
          ? heMatches >= 2 || heStrongMatches > 0 || hePunctSignals > 0
          : heMatches > 0 || hePunctSignals > 0;
      const ruSignal =
        latinTokens.length >= 2
          ? ruMatches >= 2 || ruStrongMatches > 0 || ruPunctSignals > 0
          : ruMatches > 0 || ruPunctSignals > 0;
      const heEligible = scoreHe > stayEn && scoreHe > 0 && heSignal;
      const ruEligible = scoreRu > stayEn && scoreRu > 0 && ruSignal;

      if (heEligible || ruEligible) {
        if (heEligible && (!ruEligible || scoreHe > scoreRu)) {
          latinBestDir = "en-to-he";
          latinBestDelta = scoreHe - stayEn;
        } else if (ruEligible && (!heEligible || scoreRu > scoreHe)) {
          latinBestDir = "en-to-ru";
          latinBestDelta = scoreRu - stayEn;
        } else {
          // Exact tie: break using preferredLang (defaults to 'he')
          latinBestDir = preferredLang === "ru" ? "en-to-ru" : "en-to-he";
          latinBestDelta = scoreHe - stayEn;
        }
      }
    }

    // Pick the strongest winning direction across scripts
    const candidates = [];
    if (heToEnStrong && heToEnDelta > 0) candidates.push({ dir: "he-to-en", delta: heToEnDelta });
    if (ruToEnStrong && ruToEnDelta > 0) candidates.push({ dir: "ru-to-en", delta: ruToEnDelta });
    if (latinBestDir !== "none" && latinBestDelta > 0) {
      candidates.push({ dir: latinBestDir, delta: latinBestDelta });
    }

    if (candidates.length === 0) return "none";
    candidates.sort((a, b) => b.delta - a.delta);
    return candidates[0].dir;
  }

  function isCleanSourceOnlyToken(tok, dir) {
    if (!tok || isProtectedInFixer(tok, true)) return false;
    const core = stripCoreForScore(tok);
    if (!core) return false;

    if (dir === "en-to-he" || dir === "en-to-ru") {
      if (HAS_HEBREW.test(tok) || HAS_CYRILLIC.test(tok) || !HAS_LATIN.test(tok)) return false;
      const { hasInternalHePunct, hasInternalRuPunct } = getLayoutPunctFlags(tok);
      const hasPunct = dir === "en-to-he" ? hasInternalHePunct : hasInternalRuPunct;
      if (hasPunct) return false;
      const isLikelyEn =
        isFixEnglishWord(core) ||
        isAllCapsWord(core) ||
        (core.length >= 4 && scoreEnglishWord(core) >= 0.8);
      if (!isLikelyEn) return false;
      const mappedCore = stripCoreForScore(remapTokenForFixer(tok, dir));
      const validTarget =
        dir === "en-to-he" ? isFixHebrewWord(mappedCore) : isFixRussianWord(mappedCore);
      return !validTarget;
    }

    if (dir === "he-to-en") {
      if (!HAS_HEBREW.test(tok)) return false;
      if (HE_NON_FINAL_SOFIT.test(core) || /[/'׳,]/.test(core)) return false;
      const { clean: enCore } = extractMappedEnCore(tok, "he-to-en");
      if (isFixEnglishWord(enCore)) return false;
      return (
        isFixHebrewWord(core) ||
        (!HE_FINAL_NON_SOFIT.test(core) && scoreEnglishWord(enCore) < 0)
      );
    }

    if (dir === "ru-to-en") {
      if (!HAS_CYRILLIC.test(tok)) return false;
      if (RU_IMPOSSIBLE.test(core)) return false;
      const { clean: enCore } = extractMappedEnCore(tok, "ru-to-en");
      if (isFixEnglishWord(enCore)) return false;
      return isFixRussianWord(core) || (RU_VOWELS.test(core) && scoreEnglishWord(enCore) < 0);
    }

    return false;
  }

  function evaluateMixedToken(tok, preferredLang) {
    if (!tok || isProtectedInFixer(tok, true)) return null;
    const core = stripCoreForScore(tok);
    if (!core) return null;

    // 1. Latin token -> candidate en-to-he or en-to-ru
    if (!HAS_HEBREW.test(tok) && !HAS_CYRILLIC.test(tok) && HAS_LATIN.test(tok)) {
      if (isAllCapsWord(core)) return null;

      const { hasInternalHePunct, hasInternalRuPunct } = getLayoutPunctFlags(tok);
      const isKnownEn = isFixEnglishWord(core);

      let heCand = null;
      if (!isKnownEn || hasInternalHePunct) {
        const heTok = remapTokenForFixer(tok, "en-to-he");
        const heCore = stripCoreForScore(heTok);
        if (
          heTok !== tok &&
          HAS_HEBREW.test(heCore) &&
          !/[a-zA-Z]/.test(heCore) &&
          !HE_NON_FINAL_SOFIT.test(heCore) &&
          isFixHebrewWord(heCore)
        ) {
          const strong = isStrongLatinWrongLayout(
            core,
            heCore,
            hasInternalHePunct,
            MID_WORD_HE_TARGETS
          );
          if (strong || (heCore.length >= 2 && !EN_GOOD_BIGRAMS.test(core))) {
            heCand = { dir: "en-to-he", replacement: heTok, strong, coreLen: core.length };
          }
        }
      }

      let ruCand = null;
      if (!isKnownEn || hasInternalRuPunct) {
        const ruTok = remapTokenForFixer(tok, "en-to-ru");
        const ruCore = stripCoreForScore(ruTok);
        if (
          ruTok !== tok &&
          HAS_CYRILLIC.test(ruCore) &&
          !/[a-zA-Z]/.test(ruCore) &&
          !RU_IMPOSSIBLE.test(ruCore) &&
          isFixRussianWord(ruCore)
        ) {
          const strong = isStrongLatinWrongLayout(
            core,
            ruCore.toLowerCase(),
            hasInternalRuPunct,
            MID_WORD_RU_TARGETS
          );
          if (strong || (ruCore.length >= 2 && !EN_GOOD_BIGRAMS.test(core))) {
            ruCand = { dir: "en-to-ru", replacement: ruTok, strong, coreLen: core.length };
          }
        }
      }

      if (heCand && ruCand) {
        if (heCand.strong !== ruCand.strong) return heCand.strong ? heCand : ruCand;
        return preferredLang === "ru" ? ruCand : heCand;
      }
      if (heCand) return heCand;
      if (ruCand) return ruCand;

      // Bridge-only tokens (valid English words like go/to/do/cut or 1-letter Russian prepositions like b->и)
      const bridges = {};
      if (isKnownEn) {
        const heTok = remapTokenForFixer(tok, "en-to-he");
        const heCore = stripCoreForScore(heTok);
        if (heTok !== tok && !HE_NON_FINAL_SOFIT.test(heCore) && isFixHebrewWord(heCore)) {
          bridges["en-to-he"] = heTok;
        }
      } else if (core.length === 1) {
        const ruTok = remapTokenForFixer(tok, "en-to-ru");
        const ruCore = stripCoreForScore(ruTok);
        if (ruTok !== tok && isFixRussianWord(ruCore)) {
          bridges["en-to-ru"] = ruTok;
        }
      }
      return Object.keys(bridges).length > 0 ? { bridgeOnly: bridges } : null;
    }

    // 2. Hebrew token -> candidate he-to-en
    if (HAS_HEBREW.test(tok)) {
      const { remapped: enTok, clean: enCore } = extractMappedEnCore(tok, "he-to-en");
      if (enTok === tok || !/^[a-zA-Z]+(?:'[a-zA-Z]+)?$/.test(enCore)) return null;

      if (isFixHebrewWord(core)) {
        return isFixEnglishWord(enCore) ? { bridgeOnly: { "he-to-en": enTok } } : null;
      }

      const hasNonFinalSofit = HE_NON_FINAL_SOFIT.test(core);
      const enKnown = isFixEnglishWord(enCore);
      const enValid =
        enKnown || (hasNonFinalSofit && enCore.length >= 3 && /[aeiouy]/i.test(enCore));
      if (!enValid) return null;

      const strong =
        (hasNonFinalSofit && enCore.length >= 3) ||
        (/[/'׳,]/.test(core) && enKnown && enCore.length >= 3) ||
        MID_WORD_EN_TARGETS.has(enCore.toLowerCase());
      if (strong || enCore.length >= 2) {
        return { dir: "he-to-en", replacement: enTok, strong, coreLen: enCore.length };
      }
      return null;
    }

    // 3. Cyrillic token -> candidate ru-to-en
    if (HAS_CYRILLIC.test(tok)) {
      if (isFixRussianWord(core)) return null;
      const { remapped: enTok, clean: enCore } = extractMappedEnCore(tok, "ru-to-en");
      if (enTok === tok || !/^[a-zA-Z]+(?:'[a-zA-Z]+)?$/.test(enCore)) return null;

      const isImpossibleRu = RU_IMPOSSIBLE.test(core);
      const enKnown = isFixEnglishWord(enCore);
      const enValid =
        enKnown || (isImpossibleRu && enCore.length >= 3 && /[aeiouy]/i.test(enCore));
      if (!enValid) return null;

      const strong =
        (isImpossibleRu && enCore.length >= 3) ||
        (core.length >= 3 && !RU_VOWELS.test(core) && enKnown) ||
        MID_WORD_EN_TARGETS.has(enCore.toLowerCase()) ||
        (enCore.length >= 5 && enKnown);
      const lower = enCore.toLowerCase();
      if (strong || enCore.length >= 2 || lower === "a" || lower === "i") {
        return { dir: "ru-to-en", replacement: enTok, strong, coreLen: enCore.length };
      }
      return null;
    }

    return null;
  }

  function fixMixedTokens(parts, preferredLang) {
    const outParts = parts.slice();
    const tokenIndices = [];
    const evals = [];
    for (let i = 0; i < parts.length; i += 2) {
      if (parts[i]) {
        tokenIndices.push(i);
        evals.push(evaluateMixedToken(parts[i], preferredLang));
      }
    }

    let changedTokens = 0;
    const usedDirs = new Set();

    let i = 0;
    while (i < evals.length) {
      const ev = evals[i];
      if (!ev || !ev.dir) {
        i += 1;
        continue;
      }
      const dir = ev.dir;
      const span = [
        { pos: i, replacement: ev.replacement, strong: ev.strong, coreLen: ev.coreLen },
      ];
      let j = i + 1;
      while (j < evals.length) {
        const next = evals[j];
        if (next && next.dir === dir) {
          span.push({
            pos: j,
            replacement: next.replacement,
            strong: next.strong,
            coreLen: next.coreLen,
          });
          j += 1;
        } else if (
          next &&
          next.bridgeOnly &&
          Object.prototype.hasOwnProperty.call(next.bridgeOnly, dir) &&
          j + 1 < evals.length &&
          evals[j + 1] &&
          evals[j + 1].dir === dir
        ) {
          span.push({ pos: j, replacement: next.bridgeOnly[dir], strong: false, coreLen: 0 });
          j += 1;
        } else {
          break;
        }
      }

      const realCount = span.filter((s) => s.coreLen > 0).length;
      const hasStrong = span.some((s) => s.strong);
      const totalCoreLen = span.reduce((sum, s) => sum + s.coreLen, 0);

      let shouldConvert = false;
      if (realCount === 1) {
        shouldConvert = hasStrong;
      } else if (realCount >= 2) {
        shouldConvert = dir === "he-to-en" ? hasStrong : hasStrong || totalCoreLen >= 5;
      }

      if (shouldConvert) {
        for (const item of span) {
          const partIdx = tokenIndices[item.pos];
          if (outParts[partIdx] !== item.replacement) {
            outParts[partIdx] = item.replacement;
            changedTokens += 1;
          }
        }
        usedDirs.add(dir);
      }

      i = j;
    }

    return {
      output: outParts.join(""),
      detectedDirection:
        changedTokens === 0
          ? "none"
          : usedDirs.size === 1
          ? Array.from(usedDirs)[0]
          : "mixed",
      changedTokens,
      mode: "auto",
    };
  }

  /**
   * Convert a single-line or multi-line text typed in the wrong keyboard layout.
   * Preserves whitespace, newlines, indentation, URLs, emails, handles, hashtags,
   * numbers, and (in auto mode) code-like tokens and valid mixed-language text.
   */
  function fixWrongLayoutText(text, options) {
    const opts = options || {};
    const requestedMode = FIX_MODES.has(opts.mode) ? opts.mode : "auto";
    const preferredLang = opts.preferredLang || "he";

    if (typeof text !== "string" || text.length === 0) {
      return {
        output: typeof text === "string" ? text : "",
        detectedDirection: "none",
        changedTokens: 0,
        mode: requestedMode,
      };
    }

    const parts = text.split(/(\s+)/);
    const nonSpaceTokens = [];
    for (let i = 0; i < parts.length; i += 2) {
      if (parts[i]) nonSpaceTokens.push(parts[i]);
    }

    let direction = requestedMode;
    if (requestedMode === "auto") {
      const analyzable = nonSpaceTokens.filter((t) => t && !isProtectedInFixer(t, true));
      if (analyzable.length === 0) {
        return { output: text, detectedDirection: "none", changedTokens: 0, mode: "auto" };
      }

      direction = detectFixDirection(nonSpaceTokens, preferredLang);
      const hasSourceOnly =
        direction !== "none" && analyzable.some((t) => isCleanSourceOnlyToken(t, direction));

      if (direction === "none" || analyzable.length === 1 || hasSourceOnly) {
        return fixMixedTokens(parts, preferredLang);
      }
    }

    const strictCode = requestedMode === "auto";
    let changedTokens = 0;
    const outParts = new Array(parts.length);

    for (let i = 0; i < parts.length; i++) {
      const part = parts[i];
      if (i % 2 === 1 || !part || isProtectedInFixer(part, strictCode)) {
        // Exact whitespace run or protected token
        outParts[i] = part;
        continue;
      }

      const converted = remapTokenForFixer(part, direction);
      if (converted !== part) changedTokens += 1;
      outParts[i] = converted;
    }

    return {
      output: outParts.join(""),
      detectedDirection: changedTokens > 0 ? direction : "none",
      changedTokens,
      mode: requestedMode,
    };
  }

  const api = {
    EN_TO_HE,
    HE_TO_EN,
    EN_TO_RU,
    RU_TO_EN,
    EN_TYPOS,
    BOUNDARY_CHARS,
    MID_WORD_HE_TARGETS,
    MID_WORD_RU_TARGETS,
    MID_WORD_EN_TARGETS,
    mapEnToHe,
    mapHeToEn,
    mapEnToRu,
    mapRuToEn,
    convertToken,
    convertMidWordToken,
    processAtCursor,
    attachInteractiveDemo,
    fixWrongLayoutText,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.RetypeDemoEngine = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
