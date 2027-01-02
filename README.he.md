# retype

[English](README.md) | **עברית** | [Русский](README.ru.md)

[![CI](https://github.com/uriva/retype/actions/workflows/ci.yml/badge.svg)](https://github.com/uriva/retype/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/uriva/retype)](https://github.com/uriva/retype/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Platforms: Linux · macOS · Windows](https://img.shields.io/badge/Platforms-Linux%20%C2%B7%20macOS%20%C2%B7%20Windows-informational)

תיקון שגיאות הקלדה והחלפת שפת מקלדת אוטומטית ב-100% מקומית על המחשב — בקוד פתוח (MIT) ל-**macOS**, **Windows** ו-**Linux (Wayland ו-X11)**.

**אתר ודמו חי בדפדפן:** [retype.uriv.me/he/](https://retype.uriv.me/he/) ([נסו בדפדפן](https://retype.uriv.me/he/?demo=try)) · **כלי היפוך מקלדת אונליין:** [retype.uriv.me/he/fix/](https://retype.uriv.me/he/fix/) · **אבטחה ופרטיות:** [SECURITY.md](SECURITY.md)

![הדגמה של retype: החלפת שפה מיידית מאנגלית לעברית (akuo ,usv/ הופך לשלום תודה.), תיקון שגיאות הקלדה באנגלית ואפס התערבויות בקוד](docs/demo.gif)

## התקנה מהירה

| פלטפורמה | התקנה |
| --- | --- |
| **macOS 12+ (Apple Silicon ו-Intel)** | הורידו `.dmg` מ-[retype.uriv.me/he/](https://retype.uriv.me/he/#download) (או מ-[Latest Release](https://github.com/uriva/retype/releases/latest)), או התקינו דרך Homebrew:<br>`brew tap uriva/retype https://github.com/uriva/retype && brew install --cask retype` (נדרש macOS 12 Monterey ומעלה) |
| **Windows (64-bit, ללא הרשאות מנהל)** | הורידו `Setup.exe` מ-[retype.uriv.me/he/](https://retype.uriv.me/he/#download) (או מ-[Latest Release](https://github.com/uriva/retype/releases/latest)), התקינו דרך WinGet (מובנה ב-Windows 10/11):<br>`winget install UriValevski.Retype`<br>או דרך Scoop: `scoop bucket add retype https://github.com/uriva/retype; scoop install retype` |
| **Linux (Ubuntu/Debian, Fedora/RHEL, Wayland ו-X11)** | הורידו `.deb` או `.rpm` מ-[retype.uriv.me/he/](https://retype.uriv.me/he/#download) (או מ-[Latest Release](https://github.com/uriva/retype/releases/latest)) או הריצו:<br>`curl -fsSL https://retype.uriv.me/install.sh \| sh` |

> **פתיחה ראשונה ב-macOS (גרסה מוקדמת לא חתומה):** לחצו **Open Anyway** (ב-macOS Sequoia) או **Allow Anyway** (בגרסאות קודמות) ב-**System Settings → Privacy & Security** (או הריצו `xattr -cr /Applications/Retype.app`), ואז אשרו הרשאת **Accessibility**. אם לאחר שדרוג מופיע `⇄ !` בשורת התפריטים, כבו והדליקו מחדש את Retype ב-**System Settings → Privacy & Security → Accessibility**.

חלופה מודרנית, חינמית ובקוד פתוח ל-**הפוך על הפוך (LangOver)**, **כוונתי (Kavanati)**, **Punto Switcher**, **Caramba Switcher**, **RuSwitcher**, **Unfumble** ו-**Boomkey** — ראו [השוואה מלאה וחלופות](https://retype.uriv.me/he/alternatives/).

`retype` הוא קובץ הרצה נייטיבי ב-Rust (~3 MB) שרץ 100% מקומית ברקע במהירות של פחות ממילישנייה למילה (<1 ms במקרה הגרוע, ~0.5 ms בממוצע). ללא תלויות חיצוניות, ללא השהיות וללא שום שיחות לענן. הוא מפעיל מודלים עצביים זעירים (**`CharGRU-LM` + `TypoMLP` + `ContextGRU-LM` + `wordfreq`**) ועובד מהקופסה בשתי דרכים:

- **החלפת שפה אוטומטית בין אנגלית ↔ עברית / רוסית:** מזהה אוטומטית אילו מקלדות מותקנות במחשב (`us` ↔ `il` ו/או `us` ↔ `ru` ЙЦУКЕН). ברגע שמתחילים להקליד בשפה הלא נכונה (`akuo` → `שלום`, `יקךךם` → `hello`, `ghbdtn` → `привет`, `руддщ` → `hello`), `retype` מוחק את התווים השגויים, מחליף את פריסת המקלדת של מערכת ההפעלה ומקליד מחדש את אותם מקשים פיזיים — כולל באמצע משפט דו-לשוני ותיקון מילים קצרות אחורה (`fi kdnrh` → `כן לגמרי`).
- **תיקון שגיאות הקלדה מקומי באנגלית:** מתקן החלפות אותיות (`wroks` → `works`), טעויות כתיב (`definately` → `definitely`), רווחים חסרים ושגיאות הקשר (`where ware you` → `where are you`) עם אפס התערבויות בסלנג, קישורים או קוד.

## איך Retype משתווה לחלופות

| כלי | מערכת הפעלה | קוד פתוח | החלפת שפה | תיקון שגיאות הקלדה | מחיר |
| --- | --- | --- | --- | --- | --- |
| **retype** | Linux (Wayland/X11), macOS, Windows | MIT (Rust, 100% מקומי) | אוטומטי חי באמצע מילה (EN↔HE, EN↔RU) | כן (עצבי + הקשרי באנגלית ועברית) | חינם |
| **הפוך על הפוך (LangOver)** | Windows | לא (קוד סגור) | קיצור מקשים ידני (F10) | לא | חינם |
| **כוונתי (Kavanati)** | Windows | לא (קוד סגור) | קיצור מקשים ידני | לא | חינם |
| **RuSwitcher** | macOS 13+ | MIT (Swift) | קיצור מקשים + בטא אוטומטי | בסיסי (כבוי כברירת מחדל) | חינם |
| **Unfumble** | macOS 13+ | לא (קוד סגור) | אוטומטי + ידני | לא | $14.99 אחרי ניסיון |
| **Punto Switcher** | Windows, macOS ישן | לא (קוד סגור) | אוטומטי (EN/RU) | בסיסי | חינם |

לפירוט מלא ראו [retype.uriv.me/he/alternatives/](https://retype.uriv.me/he/alternatives/).

## אבטחה ופרטיות

`retype` הוא תוכנת קוד פתוח ברישיון MIT שפועלת **100% אופליין עם אפס בקשות רשת ברקע כברירת מחדל**. גישה לרשת מתבצעת רק בפעולה יזומה שלכם: בדיקת עדכונים ידנית (`retype update --check`), הפעלה יזומה של בדיקת עדכונים תקופתית אנונימית (`retype updates on`), או לחיצה יזומה על קיצור הדיווח על באג (שעובר בדיקת פרטיות אופליין לפני העלאה, נשמר באופן פרטי לחלוטין ולעולם לא מפורסם ב-GitHub Issues; ניתן לבטל העלאות לחלוטין עם `retype reporting off`).

ב-macOS שדות סיסמה מוגנים בשתי שכבות: מערכת ההפעלה מפעילה **Secure Event Input**, ו-`retype` גם בודק ישירות את `IsSecureEventInputEnabled()` כדי להשהות הקלטה והזרקה ולנקות את הבאפר בזיכרון.

אפשר לבדוק את המודלים לגמרי אופליין עוד לפני מתן הרשאות מערכת:

```bash
retype test "definately wroks teh akuo"
```

(ב-macOS הפקודה `retype` זמינה ב-`PATH` בהתקנת Homebrew; בהתקנה מ-`.dmg` הריצו `/Applications/Retype.app/Contents/MacOS/Retype test "definately wroks teh akuo"`.)

לפרטים מלאים ראו **[SECURITY.md](SECURITY.md)**.

## תכונות עיקריות

- **Rust נייטיבי, זמני תגובה מתחת למילישנייה (<1 ms):** קובץ אחד של ~3 MB, ללא תלויות זמן ריצה, שמפעיל מודלים מקומיים (`CharGRU-LM`, `TypoMLP`, `ContextGRU-LM`, `wordfreq`) עם טעינה מוקדמת של אינדקסים לאנגלית, עברית ורוסית.
- **החלפה חיה באמצע מילה ומשפטים דו-לשוניים:** מזהה ומחליף שפה עוד לפני שלוחצים רווח (`akuo` → `שלום`, `ghbdtn` → `привет`, `יקךךם` → `hello`), תומך בתחילית עברית לפני מילים באנגלית (`ש-worker`, `ב-github`), ומטפל בצורה טבעית במשפטים כמו `אני עובד על github עכשיו`.
- **תיקון שגיאות הקלדה חכם (ניתן לכיבוי):** מתקן החלפות אותיות ושגיאות הקשר באנגלית ועברית מבלי לגעת במזהי קוד (`camelCase`, `snake_case`), קישורים או סלנג. ניתן לכבות בכל רגע דרך הסמל בסרגל המשימות או `retype typos off`.
- **ביטול מהיר (Quick Undo):** לחיצה כפולה על **Right Option** (ב-macOS) או **Right Alt** (ב-Windows ו-Linux) מיד אחרי תיקון או החלפת שפה מבטלת את הפעולה ומונעת חזרה על אותו תיקון לאותה מילה בסשן הנוכחי (ניתן להגדרה דרך `undo_hotkey` ב-`config.json`, או `"none"` לביטול).
- **קיצורי מקלדת בעברית:** ב-Linux קיצורים כמו `Ctrl+c` ו-`Ctrl+v` עוברים אוטומטית ללטינית לפני שהאפליקציה מקבלת אותם; ב-Windows קיצורי `Ctrl`/`Alt` לא משבשים את השפה.
- **סמל בסרגל המשימות / שורת התפריטים:** השהיה/חידוש, הפרדה בין החלפת שפה לתיקון שגיאות, בחירת קיצור השהיה מהמקלדת (כגון לחיצה כפולה על Right Shift) ויציאה נקייה — ב-Linux (GNOME, KDE Plasma, Sway, Hyprland ו-X11), macOS ו-Windows.

## פקודות CLI שימושיות

```bash
retype run                # הפעלת השירות בחלון הנוכחי
retype status             # מצב נוכחי, פריסות פעילות וסטטיסטיקות תיקון
retype toggle             # השהיה או חידוש (גם `retype pause` / `retype resume`)
retype switching on|off   # הפעלה או כיבוי של החלפת שפה אוטומטית בלבד
retype typos off|on       # כיבוי או הפעלה של תיקון שגיאות הקלדה
retype hotkey list        # רשימת קיצורי מקלדת זמינים להשהיה
retype ignore <word>      # הוספת מילה לרשימת ההתעלמות הקבועה
retype test "akuo ,usv/"  # בדיקת מודלים אופליין (ב-macOS מ-.dmg: `/Applications/Retype.app/Contents/MacOS/Retype test ...`)
retype bench              # מדידת ביצועים וזמני תגובה
retype reporting off|on   # שמירת דיווחים מקומית בלבד (או הפעלה מחדש של העלאה פרטית)
retype update --check     # בדיקת עדכונים ידנית
retype updates on|off     # הפעלה או כיבוי של בדיקת עדכונים אנונימית (כבוי כברירת מחדל)
retype restart            # אתחול שירות systemd (Linux)
```

## עדכון והסרה

- **macOS (Homebrew):** עדכון עם `brew upgrade --cask retype`, הסרה עם `brew uninstall --cask retype` (הוסיפו `--zap` למחיקת הגדרות). בהתקנת `.dmg`, החליפו את `Retype.app` בתיקיית `Applications` או גררו לפח.
- **Windows (WinGet / Scoop / Setup.exe):**
  - WinGet: עדכון עם `winget upgrade UriValevski.Retype`, הסרה עם `winget uninstall UriValevski.Retype`.
  - Scoop: עדכון עם `scoop update retype`, הסרה עם `scoop uninstall retype`.
  - `Setup.exe`: הריצו את הגרסה החדשה לשדרוג, או הסירו מ-**הגדרות → אפליקציות**.
- **Linux:**
  - סקריפט ההתקנה: עדכון על ידי הרצה חוזרת של `curl -fsSL https://retype.uriv.me/install.sh | sh`, והסרה עם `curl -fsSL https://retype.uriv.me/install.sh | sh -s -- --uninstall`.
  - חבילת `.deb` (Ubuntu / Debian): `sudo apt install ./retype_<version>_amd64.deb` להתקנה או עדכון, ו-`sudo apt remove retype` להסרה.
  - חבילת `.rpm` (Fedora / RHEL / Nobara / openSUSE): `sudo dnf install ./retype-<version>-1.x86_64.rpm` (או `zypper`) להתקנה או עדכון, ו-`sudo dnf remove retype` להסרה.

## התקנה דרך Nix (Linux ו-Apple Silicon macOS)

```bash
nix run github:uriva/retype -- run
```

להתקנה בפרופיל: `nix profile install github:uriva/retype`, ולסביבת פיתוח מתוך שורש הריפו: `nix develop`.
לפרטים על התקנה, הרשאות והפעלה אוטומטית ב-NixOS וב-nix-darwin ראו [מדריך Nix](docs/nix.md).

## בנייה מקוד המקור (דורש Rust / Cargo)

```bash
git clone https://github.com/uriva/retype.git
cd retype
cargo build --release
```

ב-Linux ו-macOS ניתן גם להריץ `./install.sh` מתוך תיקיית הריפו. להרצת הבדיקות: `cargo test --release`.

אם `retype` חוסך לכם הקלדה מחדש בג'יבריש, נשמח לכוכב ב-GitHub כדי שעוד משתמשים ימצאו את הפרויקט.

## רישיון

MIT — ראו [LICENSE](LICENSE).
