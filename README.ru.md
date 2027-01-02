# retype

[English](README.md) | [עברית](README.he.md) | **Русский**

[![CI](https://github.com/uriva/retype/actions/workflows/ci.yml/badge.svg)](https://github.com/uriva/retype/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/uriva/retype)](https://github.com/uriva/retype/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Platforms: Linux · macOS · Windows](https://img.shields.io/badge/Platforms-Linux%20%C2%B7%20macOS%20%C2%B7%20Windows-informational)

Бесплатная, открытая (MIT) и на 100% локальная альтернатива **Punto Switcher** и **Caramba Switcher** на Rust — для **Linux (Wayland и X11)**, **macOS** и **Windows**.

Retype следит за набором локально на вашем компьютере и мгновенно исправляет слова, набранные в неправильной раскладке (`ghbdtn` → `привет`, `[jhjij` → `хорошо`, `руддщ` → `hello`, `цщкдв` → `world`), а также опечатки в английском тексте — без облака, без телеметрии и без ложных срабатываний в коде.

**Демо в браузере и сайт:** [retype.uriv.me/ru/](https://retype.uriv.me/ru/) ([попробовать в браузере](https://retype.uriv.me/ru/?demo=try)) · **Перевод раскладки онлайн:** [retype.uriv.me/ru/fix/](https://retype.uriv.me/ru/fix/) · **Репозиторий:** [github.com/uriva/retype](https://github.com/uriva/retype) · **Безопасность и приватность:** [SECURITY.md](SECURITY.md)

![Демо работы retype: мгновенное переключение раскладки на лету, исправление английских опечаток и ноль ложных срабатываний в коде](docs/demo.gif)

## Быстрая установка

| Платформа | Установка |
| --- | --- |
| **Windows (64-bit, без прав администратора)** | Скачайте `Setup.exe` со страницы [Latest Release](https://github.com/uriva/retype/releases/latest) / [retype.uriv.me/ru/](https://retype.uriv.me/ru/#download), установите через WinGet (встроен в Windows 10/11):<br>`winget install UriValevski.Retype`<br>или через Scoop: `scoop bucket add retype https://github.com/uriva/retype; scoop install retype` |
| **macOS 12+ (Apple Silicon и Intel)** | Скачайте `.dmg` со страницы [Latest Release](https://github.com/uriva/retype/releases/latest) / [retype.uriv.me/ru/](https://retype.uriv.me/ru/#download) или установите через Homebrew:<br>`brew tap uriva/retype https://github.com/uriva/retype && brew install --cask retype` |
| **Linux (Ubuntu / Debian, Fedora / RHEL, Wayland и X11)** | Скачайте `.deb` или `.rpm` со страницы [Latest Release](https://github.com/uriva/retype/releases/latest) / [retype.uriv.me/ru/](https://retype.uriv.me/ru/#download) или выполните:<br>`curl -fsSL https://retype.uriv.me/install.sh \| sh` |

> **Первый запуск на macOS (неподписанный ранний релиз):** нажмите **Всё равно открыть** (**Open Anyway** в macOS Sequoia / **Allow Anyway** в более ранних версиях) в **Системных настройках → Конфиденциальность и безопасность** (или выполните `xattr -cr /Applications/Retype.app`), затем выдайте разрешение **Accessibility** — подробнее в [Заметках по установке](#заметки-по-установке).

## Почему Retype вместо Punto Switcher / Caramba Switcher

- **Полностью открытый исходный код (MIT) и 100% офлайн по умолчанию:**
  - Ноль фоновых сетевых запросов по умолчанию: никакой телеметрии, аккаунтов, подписок или отправки текста в облако. Вся обработка клавиш и моделей происходит локально на вашем устройстве.
  - На macOS поля ввода паролей защищены на двух уровнях: система включает **Secure Event Input**, а `retype` дополнительно проверяет `IsSecureEventInputEnabled()`, приостанавливая запись/ввод клавиш и очищая буферы в памяти.
  - Сетевые запросы выполняются только по вашему явному действию — когда вы проверяете обновления вручную (`retype update --check`), сами включаете периодическую анонимную проверку обновлений (`retype updates on`) или нажимаете горячую клавишу отправки отчёта об ошибке (отчёты хранятся приватно, никогда не публикуются в GitHub Issues, а `retype reporting off` переводит их в 100% локальный режим).
  - Проверить работу моделей полностью офлайн без выдачи каких-либо системных разрешений можно командой (в macOS `retype` доступен в `PATH` после установки через Homebrew; при установке из `.dmg` запускайте `/Applications/Retype.app/Contents/MacOS/Retype test ...`):
    ```bash
    retype test --layouts us,ru "ghbdtn rfr ltkf [jhjij"
    retype test "руддщ цщкдв еуые"
    ```
- **Работает на Linux (Wayland и X11), macOS и Windows:**
  - **Linux (Wayland и X11):** нативный pass-through через `evdev` + `uinput` с нативным определением и переключением раскладки в **GNOME (IBus)**, **KDE Plasma**, **Sway** и **Hyprland**, а также в X11 (без X11-костылей и без сбоев при быстром наборе).
  - **macOS:** нативный `CoreGraphics` `CGEventTap` + прямое переключение раскладки через Carbon `TIS` (поддерживает стандартные раскладки **Russian** и **Russian - PC**).
  - **Windows:** нативный Win32 `WH_KEYBOARD_LL` + `SendInput` + `WM_INPUTLANGCHANGEREQUEST` (установщик без UAC / прав администратора).
- **Быстрый нативный Rust-бинарник (~3 МБ, <1 мс на слово):**
  - Локальные офлайн-модели, поставляемые в каталоге `models/` (лёгкие нейросетевые символьные модели `CharGRU-LM` и частотные словари `wordfreq`), работают за доли миллисекунды на CPU без сторонних рантаймов и фризов.
- **Умное определение установленных раскладок и ноль ложных срабатываний:**
  - Переключение **Английский ↔ Русский** (QWERTY ↔ ЙЦУКЕН, включая буквы на клавишах пунктуации `х`, `ъ`, `ж`, `э`, `б`, `ю`, `ё`) включается автоматически, **только если в системе установлена русская раскладка**.
  - Не трогает код, идентификаторы (`camelCase`, `snake_case`), пути, флаги CLI (`--flag`), URL и обычные английские/русские слова.
  - Работает в реальном времени прямо по ходу слова, перед отправкой по `Enter` и при переключении языка посреди предложения — с автокоррекцией предыдущих коротких слов (`rfr ltkf` → `как дела`).
  - Также поддерживает переключение **Английский ↔ Иврит** (если в системе установлен иврит) и локальное исправление опечаток в английском.
- **Значок в трее и горячие клавиши:**
  - Пауза/возобновление, раздельное включение/выключение переключения раскладки и исправления опечаток, настраиваемая клавиша паузы (например, двойной правый `Shift`).
  - **Быстрая отмена (Quick Undo):** двойное нажатие **правого Option** (macOS) или **правого Alt** (Windows и Linux) сразу после автопереключения или исправления опечатки откатывает замену и не повторяет её для этого слова в текущей сессии (настраивается через `undo_hotkey` в `config.json`, `"none"` отключает).

## Заметки по установке

- **Windows:** Установите через WinGet (`winget install UriValevski.Retype`, обновление — `winget upgrade UriValevski.Retype`, удаление — `winget uninstall UriValevski.Retype`), через Scoop (`scoop bucket add retype https://github.com/uriva/retype; scoop install retype`, обновление — `scoop update retype`, удаление — `scoop uninstall retype`) или запустите `Retype-Setup-v<версия>-windows-x64.exe` (права администратора не требуются). При первом запуске неподписанного релиза SmartScreen может показать предупреждение — нажмите **Подробнее** → **Выполнить в любом случае**. Поддерживается стандартная русская раскладка ЙЦУКЕН.
- **macOS:** Установите через Homebrew (`brew tap uriva/retype https://github.com/uriva/retype && brew install --cask retype`, обновление — `brew upgrade --cask retype`, удаление — `brew uninstall --cask retype`) или откройте `.dmg` и перетащите **Retype** в **Программы (Applications)**. Выдайте разрешение **Универсальный доступ (Accessibility)** в **Системных настройках → Конфиденциальность и безопасность**. Если macOS заблокирует первый запуск, нажмите **Всё равно открыть** (**Open Anyway** в macOS Sequoia / **Allow Anyway** в более ранних версиях) в том же разделе настроек (или выполните `xattr -cr /Applications/Retype.app`). Если после обновления неподписанной сборки в строке меню отображается `⇄ !`, выключите и снова включите Retype в **Конфиденциальность и безопасность → Универсальный доступ (Accessibility)**. Используйте стандартную русскую раскладку (**Russian** или **Russian - PC**, не фонетическую).
- **Linux:** Установите `.deb` через Центр приложений / `sudo apt install ./retype_<версия>_amd64.deb` (Ubuntu / Debian), `.rpm` через `sudo dnf install ./retype-<версия>-1.x86_64.rpm` или `sudo zypper install` (Fedora / RHEL / Nobara / openSUSE), либо выполните `curl -fsSL https://retype.uriv.me/install.sh | sh`. Установщик автоматически добавит правило `udev` для доступа к клавиатуре и запустит пользовательский сервис `retype.service` без перезагрузки. Поддерживаются Wayland (**GNOME/IBus**, **KDE Plasma**, **Sway**, **Hyprland**) и X11; на Sway и Hyprland при запуске через `systemd --user` убедитесь, что переменные `SWAYSOCK` / `HYPRLAND_INSTANCE_SIGNATURE` импортированы в пользовательское окружение systemd (например, `systemctl --user import-environment SWAYSOCK HYPRLAND_INSTANCE_SIGNATURE`).

## Nix (Linux и Apple Silicon macOS)

```bash
nix run github:uriva/retype -- run
```

Для установки в профиль: `nix profile install github:uriva/retype`, для среды разработки из корня репозитория: `nix develop`.
Подробности об установке, правах доступа и декларативном автозапуске в NixOS и nix-darwin см. в [руководстве по Nix](docs/nix.md).

## Сборка из исходников

Требуется установленный Rust (`cargo`):

```bash
git clone https://github.com/uriva/retype.git
cd retype
cargo build --release
```

На Linux и macOS можно также запустить `./install.sh` из корня репозитория.

## Основные команды CLI

```bash
retype run                                   # Запустить фоновый сервис в текущем окне терминала
retype status                                # Статус сервиса, активные раскладки и статистика
retype toggle                                # Пауза / возобновление (также `retype pause` / `retype resume`)
retype switching on|off                      # Включить или выключить автопереключение раскладки
retype typos off|on                          # Выключить или включить исправление опечаток
retype ignore <слово>                        # Добавить слово в список исключений
retype test --layouts us,ru "ghbdtn [jhjij"  # Проверить работу модели офлайн (в macOS с Homebrew — `retype`, из `.dmg` — `/Applications/Retype.app/Contents/MacOS/Retype test ...`)
retype bench                                 # Измерить скорость запуска и определения раскладки
retype reporting off|on                      # Хранить отчёты только локально (или снова включить приватную отправку)
retype updates on|off                        # Включить или выключить периодическую анонимную проверку обновлений (выкл. по умолчанию)
retype restart                               # Перезапустить сервис systemd (Linux)
```

Если `retype` экономит вам время и спасает от перепечатывания текста в неверной раскладке, поставьте звезду репозиторию на GitHub — это помогает другим пользователям найти проект.

## Лицензия

MIT — см. [LICENSE](LICENSE).
