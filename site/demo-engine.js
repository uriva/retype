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
      "a about above accuse acre across act add after again against age ago air all almost alone along already also always am among an and another any anyone anything app apple apply are area around as ask at auto autocorrect away " +
      "back bad bang bar base be bear beat because become been before begin behind being believe below best better between big bit black block blog blue board body book both box boy break bring browser build built business but buy by bye " +
      "call came can car card care cargo case cat catch cause center change check child city class clean clear cli click close cloud code coffee cold color come coming company computer config const control cool copy core could country course cover create css cure curl current cut " +
      "dark data date day dead deal deep default demo desk desktop dev did different do does dog done door down download draw drive drop dry during " +
      "each early earth east easy echo edit else email empty end engine english enough enter error even ever every everyone everything example exit expect experience explain export eye " +
      "face fact fail fair fall false family far fare fast father feel feet few field file fill final find fine finger finish fire first fish five fix fixed floor flow fly focus follow food foot for force form format forward found four free friend from front full fun function future " +
      "game gave general get git github give given glass go god goes going good got great green ground group grow guava guess guns guy " +
      "had half hand happen happy hard has have he head hear heart heat heavy hebrew hello help her here hey hi high him his history hit hold home hope hot hour house how however html http https human " +
      "i idea if ignore image import in include index info input inside install instead into is issue it its " +
      "job join json just " +
      "keep key keyboard kind knew know known " +
      "land language large last late later launch law layout lead learn least leave left less let letter level life light like line link linux list listen little live local lock log long look loop lose lost lot love low " +
      "mac macos made mail main make man many map mark market match matter may maybe me mean meet member memory men menu message might mind mine minute miss mit mode model modern moment money month more morning most mother move movie much music must my " +
      "name near neck need never new news next nice night no none normal north not note nothing notice now npm null number " +
      "of off offer office offline often oh ok okay old on once one only open option or order other our out outside over own " +
      "page paid pair paper part party pass past path pause pay people per perhaps person phone photo pick picture piece place plan play please point poor pop post power press pretty price print privacy private problem process product program project prompt public pull push put python " +
      "question quick quiet quite " +
      "race radio rain raise ran range rate rather reach read readme ready real really reason receive recent record red release remain remember remove repeat replace reply report repo rest result return retype right ring rise road rock role room root round row rule run running rust " +
      "safe said same save saw say school screen script sea search second secret section security see seem seen select self send sense sent sentence separate serve server service set seven several share she ship short should show side sign simple since single sit site six size sleep slow small smart smile snow so social soft software some someone something sometimes soon sorry sort sound source south space speak special speed spell spend spent split spot spring square ssh stand star start state stay step still stop store story straight strange street strong structure study stuff style such sudo suggest summer sun super support sure surface switch system " +
      "table take talk tall tap task team tech tell ten term terminal test text than thank thanks that the their them then there these they thing think third this those though thought three through throw thus time tiny tip title to today together told tomorrow too took tool top total touch toward town track trade train tree trigger trip true trust try turn two type typing " +
      "ubuntu ui uncut under understand undo unit unix unless until unto up update upon url us usb use used user using usual usually " +
      "value var version very via video view visit voice " +
      "wait walk wall want war warm was wash watch water way we wear weather web website week weight well went were west what whatever when where whether which while white who whole whom whose why wide wife will win wind window windows winter wish with within without woman women won wonder wood word words work working works world worry worse worst worth would write writing written wrong wrote " +
      "yeah year years yellow yes yesterday yet you young your yours yourself zero zip"
    ).split(" ")
  );

  // Common everyday Hebrew words (exact Unicode Hebrew — tested after SI-1452 mapping)
  const HE_WORDS = new Set(
    (
      "אבל אביב או אוהב אוהבת אוכל אולי אומר אומרת אופליין אוטומטי אוטומטית אות אותו אותה אותי אותך אותנו אז אח אחד אחלה אחרי אחת אי אימייל אין איפה איך איתי איתך איתו איתה אל אלה אלוף אם אמא אמצע אנגלית אנא אנחנו אני אנשים אפילו אפליקציה אפשר ארבע ארץ אש אתה את אתם אתן אתמול " +
      "בא בוא בואי בודק בודקת בוקר בחור בטח בטוח בי בין בית בך בכל בכלל בלי במקום במיוחד בנו בסדר בעד בעיה בעצם בבקשה בקיצור בקשה ברור בריאות בשביל בת " +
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
      "מאוד מאמין מאמינה מגניב מדבר מדברת מה מהיר מדהים מוביל מוכן מושלם מותר מוזיקה מחכה מחליף מחר מחשב מיד מיוחד מייל מילה מילים מים מי מישהו מלך ממש ממך ממנו ממנה ממני מנסה מסך מעולה מעל מעניין מפעיל מערכת מקום מקומי מקלדת מקליד מקלידה מרגיש מרחוק משהו מתוקן מתקן מתי " +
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

  // Single-letter Hebrew proclitic prefixes (ב, ה, ו, כ, ל, מ, ש)
  const HE_PREFIXES = new Set(["ב", "ה", "ו", "כ", "ל", "מ", "ש"]);
  const HE_SOFITS = /[ךםןףץ]/;
  const HE_NON_FINAL_SOFIT = /[ךםןףץ](?=[\u05D0-\u05EA])/;
  const HAS_HEBREW = /[\u05D0-\u05EA]/;
  const HAS_LATIN = /[a-zA-Z]/;
  const BOUNDARY_CHARS = new Set([" ", "\n", ".", "!", "?", ","]);
  const MID_WORD_HE_TO_EN_EXTRA = new Set([
    "retype",
    "thanks",
    "friend",
    "computer",
    "message",
    "morning",
    "coffee",
    "perfect",
  ]);

  // Precomputed prefix tables so mid-word switching never fires mid-prefix of a real word
  const EN_PREFIXES = new Set();
  const EN_STRICT_PREFIXES = new Set();
  for (const word of EN_WORDS) {
    for (let i = 1; i <= word.length; i++) {
      const p = word.slice(0, i);
      EN_PREFIXES.add(p);
      if (i < word.length) EN_STRICT_PREFIXES.add(p);
    }
  }
  for (const typo of Object.keys(EN_TYPOS)) {
    for (let i = 1; i <= typo.length; i++) {
      EN_PREFIXES.add(typo.slice(0, i));
    }
  }

  const HE_WORD_PREFIXES = new Set();
  const HE_STRICT_PREFIXES = new Set();
  for (const word of HE_WORDS) {
    for (let i = 1; i <= word.length; i++) {
      const p = word.slice(0, i);
      HE_WORD_PREFIXES.add(p);
      if (i < word.length) HE_STRICT_PREFIXES.add(p);
    }
  }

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
    if (!rawToken || isProtectedCodeOrSymbol(rawToken)) return null;

    const prevLower = (prevWord || "").toLowerCase();

    // 1. Check whole-token EN->HE first (handles layout-key punctuation like t,v -> אתה, ,usv/ -> תודה.)
    if (!HAS_HEBREW.test(rawToken) && HAS_LATIN.test(rawToken)) {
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

      // Wrong-layout EN->HE check (only when lowercase or normal sentence start)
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
   * Immediately fix unambiguous wrong-layout words mid-word (before Space or punctuation),
   * while guaranteeing real English/Hebrew words and their prefixes are never touched.
   */
  function tryMidWordSwitch(rawToken) {
    if (!rawToken || rawToken.length < 4 || isProtectedCodeOrSymbol(rawToken)) {
      return null;
    }

    // 1. Unambiguous EN->HE mid-word (e.g. akuo -> שלום, ,usv -> תודה, gcrh, -> עברית)
    if (!HAS_HEBREW.test(rawToken) && HAS_LATIN.test(rawToken)) {
      const lower = rawToken.toLowerCase();
      if (rawToken !== lower && rawToken !== rawToken[0].toUpperCase() + lower.slice(1)) {
        return null;
      }
      if (EN_PREFIXES.has(lower)) return null;
      const heMapped = mapEnToHe(lower);
      if (heMapped && HE_WORDS.has(heMapped) && !HE_STRICT_PREFIXES.has(heMapped)) {
        return {
          replacement: heMapped,
          kind: "switch",
          fromLayout: "EN",
          toLayout: "HE",
          badge: "mid-word · EN→HE",
          midWord: true,
        };
      }
      return null;
    }

    // 2. Unambiguous HE->EN mid-word (e.g. יקךךם -> hello, 'םרךג -> world, ךןמוס -> linux)
    if (HAS_HEBREW.test(rawToken)) {
      if (isKnownHebrewWord(rawToken) || HE_WORD_PREFIXES.has(rawToken)) {
        return null;
      }
      const enMapped = mapHeToEn(rawToken);
      if (!enMapped || !/^[a-z]+$/.test(enMapped) || enMapped.length < 4) {
        return null;
      }
      if (!EN_WORDS.has(enMapped) || EN_STRICT_PREFIXES.has(enMapped)) {
        return null;
      }
      const impossibleHebrew =
        HE_NON_FINAL_SOFIT.test(rawToken) || /['׳\/,.]/.test(rawToken);
      if (impossibleHebrew || MID_WORD_HE_TO_EN_EXTRA.has(enMapped)) {
        return {
          replacement: enMapped,
          kind: "switch",
          fromLayout: "HE",
          toLayout: "EN",
          badge: "mid-word · HE→EN",
          midWord: true,
        };
      }
    }

    return null;
  }

  /**
   * Process a textarea/input value after user input at `cursorPos`.
   * Triggers on whitespace, punctuation (`.`, `!`, `?`, `,`), or unambiguous mid-word wrong-layout words.
   */
  function processAtCursor(value, cursorPos, ignoredToken) {
    if (typeof value !== "string" || cursorPos < 2) return null;
    const lastChar = value[cursorPos - 1];

    // 1. Boundary character: space, newline, or sentence punctuation (., !, ?, ,)
    if (BOUNDARY_CHARS.has(lastChar)) {
      const beforeBoundary = value.slice(0, cursorPos - 1);
      const wordStart =
        Math.max(beforeBoundary.lastIndexOf(" "), beforeBoundary.lastIndexOf("\n")) + 1;
      const rawToken = beforeBoundary.slice(wordStart);
      if (!rawToken) return null;

      // On SI-1452, `,` maps to `ת` and `.` maps to `ץ` (e.g. `tuvc,` -> `אוהבת`, `tr.` -> `ארץ`).
      // Check if `rawToken + lastChar` is itself a Hebrew word or Hebrew-word prefix before treating
      // `,`/`.` as English punctuation.
      if (
        (lastChar === "," || lastChar === ".") &&
        !HAS_HEBREW.test(rawToken) &&
        HAS_LATIN.test(rawToken)
      ) {
        const combined = rawToken + lastChar;
        if (!ignoredToken || combined !== ignoredToken) {
          const lowerCombined = combined.toLowerCase();
          if (
            combined === lowerCombined ||
            combined === combined[0].toUpperCase() + lowerCombined.slice(1)
          ) {
            const heCombined = mapEnToHe(lowerCombined);
            if (heCombined) {
              if (HE_WORDS.has(heCombined) && !HE_STRICT_PREFIXES.has(heCombined)) {
                const nextValue =
                  value.slice(0, wordStart) + heCombined + value.slice(cursorPos);
                const nextCursor = wordStart + heCombined.length;
                return {
                  beforeValue: value,
                  afterValue: nextValue,
                  beforeCursor: cursorPos,
                  afterCursor: nextCursor,
                  from: combined,
                  to: heCombined,
                  kind: "switch",
                  fromLayout: "EN",
                  toLayout: "HE",
                  badge: "mid-word · EN→HE",
                  midWord: true,
                };
              }
              if (HE_WORD_PREFIXES.has(heCombined)) {
                return null;
              }
            }
          }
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

      const nextValue =
        value.slice(0, wordStart) + result.replacement + lastChar + value.slice(cursorPos);
      const nextCursor = wordStart + result.replacement.length + 1;

      return {
        beforeValue: value,
        afterValue: nextValue,
        beforeCursor: cursorPos,
        afterCursor: nextCursor,
        from: rawToken,
        to: result.replacement,
        kind: result.kind,
        fromLayout: result.fromLayout,
        toLayout: result.toLayout,
        badge: result.badge,
      };
    }

    // 2. Immediate mid-word switch when cursor is at the end of the current token
    if (cursorPos < value.length && !/\s/.test(value[cursorPos])) {
      return null;
    }
    const beforeCursor = value.slice(0, cursorPos);
    const wordStart =
      Math.max(beforeCursor.lastIndexOf(" "), beforeCursor.lastIndexOf("\n")) + 1;
    const rawToken = beforeCursor.slice(wordStart);
    if (!rawToken || (ignoredToken && rawToken === ignoredToken)) return null;

    const mid = tryMidWordSwitch(rawToken);
    if (!mid || mid.replacement === rawToken) return null;

    const nextValue = value.slice(0, wordStart) + mid.replacement + value.slice(cursorPos);
    const nextCursor = wordStart + mid.replacement.length;

    return {
      beforeValue: value,
      afterValue: nextValue,
      beforeCursor: cursorPos,
      afterCursor: nextCursor,
      from: rawToken,
      to: mid.replacement,
      kind: mid.kind,
      fromLayout: mid.fromLayout,
      toLayout: mid.toLayout,
      badge: mid.badge,
      midWord: true,
    };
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
          statusEl.textContent =
            fix.toLayout === "HE"
              ? copy.switchedHe || "switched → HE"
              : copy.switchedEn || "switched → EN";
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

    function handleInput() {
      updateClearVisibility();
      if (lastFix && input.value !== lastFix.afterValue) {
        if (lastFix.midWord && input.value === lastFix.afterValue + " ") {
          lastFix = {
            ...lastFix,
            beforeValue: lastFix.beforeValue + " ",
            afterValue: lastFix.afterValue + " ",
            beforeCursor: lastFix.beforeCursor + 1,
            afterCursor: lastFix.afterCursor + 1,
            midWord: false,
          };
        } else if (undoBtn) {
          undoBtn.hidden = true;
        }
      }
      const pos = input.selectionStart != null ? input.selectionStart : input.value.length;
      const fix = processAtCursor(input.value, pos, ignoredOnce);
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
      stopChip() {
        if (chipTimer) {
          clearTimeout(chipTimer);
          chipTimer = null;
        }
      },
    };
  }

  const api = {
    EN_TO_HE,
    HE_TO_EN,
    EN_TYPOS,
    mapEnToHe,
    mapHeToEn,
    convertToken,
    tryMidWordSwitch,
    processAtCursor,
    attachInteractiveDemo,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.RetypeDemoEngine = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
