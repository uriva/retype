import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(import.meta.dirname, "..");
const engine = require(path.join(REPO_ROOT, "site/demo-engine.js"));

function typeSequence(seq, initial = "") {
  let value = initial;
  const events = [];
  for (const ch of Array.from(seq)) {
    value += ch;
    const fix = engine.processAtCursor(value, value.length, null);
    if (fix) {
      value = fix.afterValue;
      events.push(fix);
    }
  }
  return { value, events };
}

test("space and enter boundaries convert wrong-layout words and English typos", () => {
  const spEnToHe = engine.processAtCursor("tbh ", 4);
  assert.equal(spEnToHe?.afterValue, "אני ");
  assert.equal(spEnToHe?.toLayout, "HE");

  const nlHeToEn = engine.processAtCursor("ןא\n", 3);
  assert.equal(nlHeToEn?.afterValue, "it\n");
  assert.equal(nlHeToEn?.toLayout, "EN");

  const spTypo = engine.processAtCursor("becuase ", 8);
  assert.equal(spTypo?.afterValue, "because ");
  assert.equal(spTypo?.kind, "typo");

  const nlTypo = engine.processAtCursor("definately\n", 11);
  assert.equal(nlTypo?.afterValue, "definitely\n");

  const ctxTypo = engine.processAtCursor("where ware ", 11);
  assert.equal(ctxTypo?.afterValue, "where are ");

  const heSlash = engine.processAtCursor(",usv/ ", 6);
  assert.equal(heSlash?.afterValue, "תודה. ");
});

test("punctuation boundaries (. ! ? , ; :) trigger fixes and preserve punctuation", () => {
  const cases = [
    ["becuase.", "because."],
    ["wroks!", "works!"],
    ["definately?", "definitely?"],
    ["teh,", "the,"],
    ["wroks;", "works;"],
    ["teh:", "the:"],
    ["where ware?", "where are?"],
    ["akuo!", "שלום!"],
    ["akuo.", "שלום."],
    ["akuo,", "שלום,"],
    ["יקךךם!", "hello!"],
    ["יקךךם?", "hello?"],
    ["יקךךם.", "hello."],
    ["nv?", "מה?"],
    ["fi!", "כן!"],
    ["kt.", "לא."],
    ["tbh:", "אני:"],
  ];

  for (const [input, expected] of cases) {
    const fix = engine.processAtCursor(input, input.length);
    assert.ok(fix, `Expected fix for ${JSON.stringify(input)}`);
    assert.equal(fix.afterValue, expected, `Input ${JSON.stringify(input)}`);
    assert.equal(fix.afterCursor, expected.length);
  }
});

test("Hebrew-layout punctuation keys (, . ;) do not prematurely split Hebrew words", () => {
  // Typing "בית " (ch, )
  assert.equal(engine.processAtCursor("ch,", 3), null);
  const bayit = engine.processAtCursor("ch, ", 4);
  assert.equal(bayit?.afterValue, "בית ");

  // Typing "כיף " (fh; )
  assert.equal(engine.processAtCursor("fh;", 3), null);
  const kef = engine.processAtCursor("fh; ", 4);
  assert.equal(kef?.afterValue, "כיף ");

  // Typing "להתראות" (kv,rtu,) — must not split at "kv,"
  assert.equal(engine.processAtCursor("kv,", 3), null);
  const lehitraot = typeSequence("kv,rtu,");
  assert.equal(lehitraot.value, "להתראות");

  // Typing "won't" on Hebrew layout (׳םמ,א) — must not split at ","
  assert.equal(engine.processAtCursor("׳םמ,", 4), null);
});

test("mid-word wrong-layout auto-switching works live without pressing Space", () => {
  const midCases = [
    ["akuo", "שלום", "HE"],
    ["Akuo", "שלום", "HE"],
    [",usv", "תודה", "HE"],
    ["cuer", "בוקר", "HE"],
    ["gcrh,", "עברית", "HE"],
    ["יקךךם", "hello", "EN"],
    ["׳םרךג", "world", "EN"],
    ["'םרךג", "world", "EN"],
    ["ךןמוס", "linux", "EN"],
    ["רקאטפק", "retype", "EN"],
  ];

  for (const [typed, expected, toLayout] of midCases) {
    const { value, events } = typeSequence(typed);
    assert.equal(value, expected, `Mid-word typing ${JSON.stringify(typed)}`);
    assert.equal(events.length, 1);
    assert.equal(events[0].midWord, true);
    assert.equal(events[0].toLayout, toLayout);
    assert.equal(events[0].badge, "mid-word · local");
  }

  // Must not trigger mid-word inside a longer token or when allowMidWord is false
  assert.equal(engine.processAtCursor("akuox", 4), null);
  assert.equal(engine.processAtCursor("akuo", 4, null, { allowMidWord: false }), null);
  assert.equal(engine.processAtCursor("akuo", 4, "akuo"), null);
});

test("zero false positives on real English, real Hebrew, code, URLs, and punctuation", () => {
  const safeInputs = [
    "hello ",
    "hello.",
    "world!",
    "works, ",
    "thanks?",
    "retype.uriv.me ",
    "https://github.com/uriva/retype ",
    "const user_id = 42; ",
    "myFunc ",
    "API ",
    "MIT ",
    "v0.3.20 ",
    "./retype ",
    "--help ",
    "שלום ",
    "שלום!",
    "תודה.",
    "בוקר טוב, ",
    "בדיקה? ",
    "מעולה! ",
    "אנגלית ",
    "עברית ",
    "привет ",
    "хорошо! ",
    "спасибо. ",
    "как дела? ",
    "[foo] ",
    "arr[0] ",
  ];

  for (const sample of safeInputs) {
    const { value, events } = typeSequence(sample);
    assert.equal(value, sample, `Unexpected change for ${JSON.stringify(sample)}`);
    assert.equal(events.length, 0, `Unexpected events for ${JSON.stringify(sample)}`);
  }
});

test("Russian/English wrong-layout switching works mid-word and on boundaries with punctuation keys", () => {
  const ruMidCases = [
    ["ghbdtn", "привет", "RU"],
    ["Ghbdtn", "Привет", "RU"],
    ["[jhjij", "хорошо", "RU"],
    ["cgfcb,j", "спасибо", "RU"],
    ["ghjuhfvvf", "программа", "RU"],
    ["руддщ", "hello", "EN"],
    ["цщкдв", "world", "EN"],
    ["куензу", "retype", "EN"],
  ];

  for (const [typed, expected, toLayout] of ruMidCases) {
    const { value, events } = typeSequence(typed);
    assert.equal(value, expected, `Mid-word RU/EN typing ${JSON.stringify(typed)}`);
    assert.equal(events.length, 1);
    assert.equal(events[0].midWord, true);
    assert.equal(events[0].toLayout, toLayout);
  }

  // Russian punctuation-key prefix guard: ',' (б) must not split 'cgfcb,' before 'j'
  assert.equal(engine.processAtCursor("cgfcb,", 6), null);

  // Boundary conversions for short words & trailing slash (Russian period)
  assert.equal(engine.processAtCursor("rfr ", 4)?.afterValue, "как ");
  assert.equal(engine.processAtCursor("ltkf ", 5)?.afterValue, "дела ");
  assert.equal(engine.processAtCursor("ghbdtn/ ", 8)?.afterValue, "привет. ");
  assert.equal(engine.processAtCursor("еуые ", 5)?.afterValue, "test ");
  assert.equal(engine.processAtCursor("руддщ!", 6)?.afterValue, "hello!");
});

test("attachInteractiveDemo preserves Undo across trailing Space after mid-word switch", () => {
  const listeners = {};
  const input = {
    value: "",
    selectionStart: 0,
    addEventListener(ev, fn) {
      listeners[ev] = fn;
    },
    setSelectionRange(pos) {
      this.selectionStart = pos;
    },
    focus() {},
  };
  const undoListeners = {};
  const undoBtn = {
    hidden: true,
    addEventListener(ev, fn) {
      undoListeners[ev] = fn;
    },
  };
  const pillEl = {
    textContent: "EN",
    classList: { add() {}, remove() {} },
  };
  const statusEl = { textContent: "" };
  const traceEl = { textContent: "" };
  const badgeEl = { textContent: "", style: { display: "none" } };

  engine.attachInteractiveDemo({
    input,
    pillEl,
    statusEl,
    traceEl,
    badgeEl,
    undoBtn,
    copy: { midWordHe: "mid-word → HE" },
  });

  // Type "akuo" char by char
  for (const ch of "akuo") {
    input.value += ch;
    input.selectionStart = input.value.length;
    listeners.input({ inputType: "insertText" });
  }
  assert.equal(input.value, "שלום");
  assert.equal(statusEl.textContent, "mid-word → HE");
  assert.equal(undoBtn.hidden, false);

  // Press Space right after mid-word switch: Undo should remain available
  input.value += " ";
  input.selectionStart = input.value.length;
  listeners.input({ inputType: "insertText" });
  assert.equal(input.value, "שלום ");
  assert.equal(undoBtn.hidden, false);

  // Click Undo: restores "akuo "
  undoListeners.click();
  assert.equal(input.value, "akuo ");
  assert.equal(undoBtn.hidden, true);

  // Backspace deletion to "akuo" must NOT immediately re-switch mid-word
  input.value = "akuo";
  input.selectionStart = 4;
  listeners.input({ inputType: "deleteContentBackward" });
  assert.equal(input.value, "akuo");
});

function validateHtmlPage(relPath, opts) {
  const fullPath = path.join(REPO_ROOT, relPath);
  const html = fs.readFileSync(fullPath, "utf8");

  // 1. Exactly one demo-engine.js script tag, in <body> (not in <head>)
  const headMatch = html.match(/<head>([\s\S]*?)<\/head>/i);
  const bodyMatch = html.match(/<body>([\s\S]*?)<\/body>/i);
  assert.ok(headMatch && bodyMatch, `${relPath}: missing head or body`);
  assert.equal(
    (headMatch[1].match(/demo-engine\.js/g) || []).length,
    0,
    `${relPath}: <head> must not load duplicate render-blocking demo-engine.js`
  );
  assert.equal(
    (bodyMatch[1].match(/<script\s+src="\/demo-engine\.js"><\/script>/g) || []).length,
    1,
    `${relPath}: <body> must load /demo-engine.js once`
  );

  // 2. All JSON-LD scripts parse cleanly and include SoftwareApplication + FAQPage
  const jsonLdMatches = [...html.matchAll(/<script\s+type="application\/ld\+json">([\s\S]*?)<\/script>/g)];
  assert.ok(jsonLdMatches.length >= 2, `${relPath}: expected SoftwareApplication + FAQPage JSON-LD`);
  const jsonLds = jsonLdMatches.map((m, idx) => {
    try {
      return JSON.parse(m[1]);
    } catch (err) {
      assert.fail(`${relPath}: invalid JSON-LD #${idx + 1}: ${err.message}`);
    }
  });
  const appSchema = jsonLds.find((j) => j["@type"] === "SoftwareApplication");
  const faqSchema = jsonLds.find((j) => j["@type"] === "FAQPage");
  assert.ok(appSchema, `${relPath}: missing SoftwareApplication JSON-LD`);
  assert.ok(faqSchema && Array.isArray(faqSchema.mainEntity) && faqSchema.mainEntity.length >= 4, `${relPath}: missing or sparse FAQPage JSON-LD`);

  // 3. All inline JS scripts parse cleanly
  const inlineScripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  assert.ok(inlineScripts.length >= 2, `${relPath}: expected head theme script + main body script`);
  inlineScripts.forEach((m, idx) => {
    assert.doesNotThrow(
      () => new vm.Script(m[1], { filename: `${relPath}#script-${idx}` }),
      `${relPath}: inline script #${idx} syntax error`
    );
  });

  // 4. Balanced structural HTML tags
  for (const tag of [
    "html",
    "head",
    "body",
    "header",
    "main",
    "section",
    "details",
    "summary",
    "footer",
    "script",
    "style",
    "table",
    "thead",
    "tbody",
    "tr",
    "th",
    "td",
  ]) {
    const opens = (html.match(new RegExp(`<${tag}(?:\\s|>)`, "gi")) || []).length;
    const closes = (html.match(new RegExp(`</${tag}>`, "gi")) || []).length;
    assert.equal(opens, closes, `${relPath}: unbalanced <${tag}> tags (${opens} open vs ${closes} close)`);
  }

  // 5. Required canonical, OG & Twitter metadata preserved
  if (opts.canonical) {
    assert.ok(
      html.includes(`<link rel="canonical" href="${opts.canonical}" />`),
      `${relPath}: missing canonical ${opts.canonical}`
    );
    assert.ok(
      html.includes(`<meta property="og:url" content="${opts.canonical}" />`),
      `${relPath}: missing og:url ${opts.canonical}`
    );
  }
  const expectedOgImage =
    opts.expectedOgImage ||
    (opts.isRussian ? "https://retype.uriv.me/og-ru.png?v=1" : "https://retype.uriv.me/og.png?v=6");
  assert.ok(
    html.includes(`<meta property="og:image" content="${expectedOgImage}" />`),
    `${relPath}: missing og:image ${expectedOgImage}`
  );
  assert.ok(
    html.includes(`<meta property="og:image:secure_url" content="${expectedOgImage}" />`),
    `${relPath}: missing og:image:secure_url ${expectedOgImage}`
  );
  assert.ok(
    html.includes(`<meta name="twitter:image" content="${expectedOgImage}" />`),
    `${relPath}: missing twitter:image ${expectedOgImage}`
  );
  for (const prop of ['property="og:title"', 'property="og:description"', 'property="og:image"', 'property="og:url"', 'name="twitter:card"', 'name="twitter:image"']) {
    assert.ok(html.includes(prop), `${relPath}: missing ${prop}`);
  }
  if (opts.hreflangs) {
    for (const [lang, href] of Object.entries(opts.hreflangs)) {
      assert.ok(
        html.includes(`<link rel="alternate" hreflang="${lang}" href="${href}" />`),
        `${relPath}: missing hreflang=${lang} -> ${href}`
      );
    }
  }
  if (opts.isHebrew) {
    assert.ok(html.includes('<html lang="he" dir="rtl">'), `${relPath}: missing Hebrew RTL html attrs`);
    assert.ok(html.includes('<meta property="og:locale" content="he_IL" />'), `${relPath}: missing og:locale=he_IL`);
  }
  if (opts.isRussian) {
    assert.ok(html.includes('<html lang="ru">'), `${relPath}: missing Russian html lang attr`);
    assert.ok(html.includes('<meta property="og:locale" content="ru_RU" />'), `${relPath}: missing og:locale=ru_RU`);
  }

  // 6. Hero secondary CTA is Star on GitHub with inline SVG star
  assert.ok(html.includes(opts.starCtaText), `${relPath}: missing Star CTA "${opts.starCtaText}"`);
  assert.ok(html.includes("<polygon points="), `${relPath}: missing inline SVG star polygon`);

  // 7. FAQ section present & no stale xattr path
  const faqJsonText = JSON.stringify(faqSchema);
  assert.ok(
    !faqJsonText.includes("xattr -cr ./retype"),
    `${relPath}: stale xattr -cr ./retype still in JSON-LD FAQ`
  );
  const faqSectionMatch = html.match(/<section class="faq-section[\s\S]*?<\/section>/);
  assert.ok(faqSectionMatch, `${relPath}: missing faq-section`);
  assert.ok(
    !faqSectionMatch[0].includes("xattr -cr ./retype"),
    `${relPath}: stale xattr -cr ./retype still in visible FAQ`
  );
  if (opts.requireMacGatekeeperFaq) {
    assert.ok(
      faqJsonText.includes("xattr -cr /Applications/Retype.app"),
      `${relPath}: JSON-LD FAQ must reference /Applications/Retype.app`
    );
    assert.ok(
      faqSectionMatch[0].includes("xattr -cr /Applications/Retype.app"),
      `${relPath}: visible FAQ must reference /Applications/Retype.app`
    );
  }
  if (opts.forbidEmDash) {
    assert.ok(!html.includes("—") && !html.includes("&mdash;"), `${relPath}: must not contain em dashes`);
  }

  // 8. Linux .deb & .rpm button + version.json linuxDeb / linuxRpm wiring present
  assert.ok(html.includes('id: "linux-deb-btn"'), `${relPath}: missing linux-deb-btn id`);
  assert.ok(html.includes('assetKey: "linuxDeb"'), `${relPath}: missing linuxDeb assetKey wiring`);
  assert.ok(html.includes('id: "linux-rpm-btn"'), `${relPath}: missing linux-rpm-btn id`);
  assert.ok(html.includes('assetKey: "linuxRpm"'), `${relPath}: missing linuxRpm assetKey wiring`);

  return { html, appSchema, faqSchema, faqSectionHtml: faqSectionMatch[0] };
}

test("site/index.html structure, scripts, metadata, FAQs, CTA, and footer links", () => {
  const { html } = validateHtmlPage("site/index.html", {
    canonical: "https://retype.uriv.me/",
    hreflangs: {
      en: "https://retype.uriv.me/",
      he: "https://retype.uriv.me/he/",
      ru: "https://retype.uriv.me/ru/",
      "x-default": "https://retype.uriv.me/",
    },
    starCtaText: "<span>Star on GitHub</span>",
    requireMacGatekeeperFaq: true,
  });
  assert.ok(html.includes('href="/ru/" hreflang="ru" lang="ru">Русский</a>'), "site/index.html: missing Russian language switcher link");
  const dlSectionMatch = html.match(/<section id="download"[\s\S]*?<\/section>/);
  assert.ok(dlSectionMatch, "site/index.html: missing download section");
  const dlHtml = dlSectionMatch[0];
  const dlButtonsMatch = dlHtml.match(/<div id="download-buttons"[\s\S]*?<\/div>\s*<\/div>/);
  assert.ok(dlButtonsMatch, "site/index.html: missing #download-buttons");
  assert.ok(
    dlButtonsMatch[0].includes("brew tap uriva/retype https://github.com/uriva/retype &amp;&amp; brew install --cask retype"),
    "site/index.html: Homebrew Cask one-liner must be directly visible in #download-buttons"
  );
  const firstOpenMatch = dlHtml.match(/<p id="first-open-note"[\s\S]*?<\/p>/);
  assert.ok(firstOpenMatch, "site/index.html: missing #first-open-note");
  assert.ok(
    firstOpenMatch[0].includes("xattr -cr /Applications/Retype.app") &&
      firstOpenMatch[0].includes("Open Anyway") &&
      firstOpenMatch[0].includes("Allow Anyway"),
    "site/index.html: #first-open-note must surface xattr -cr /Applications/Retype.app alongside Open Anyway and Allow Anyway"
  );
  assert.ok(
    dlHtml.includes("retype test"),
    "site/index.html: install area must mention offline retype test before granting Accessibility permission"
  );
  const footerMatch = html.match(/<footer[\s\S]*?<\/footer>/);
  assert.ok(footerMatch, "site/index.html: missing footer");
  assert.ok(footerMatch[0].includes('href="/alternatives/"'), "site/index.html: footer missing /alternatives/ link");
  assert.ok(footerMatch[0].includes('href="/linux/"'), "site/index.html: footer missing /linux/ link");
});

test("site/he/index.html structure, scripts, metadata, FAQs, Hebrew keywords, and footer links", () => {
  const { html, faqSchema, faqSectionHtml } = validateHtmlPage("site/he/index.html", {
    canonical: "https://retype.uriv.me/he/",
    hreflangs: {
      en: "https://retype.uriv.me/",
      he: "https://retype.uriv.me/he/",
      ru: "https://retype.uriv.me/ru/",
      "x-default": "https://retype.uriv.me/",
    },
    isHebrew: true,
    starCtaText: "<span>כוכב ב-GitHub</span>",
    requireMacGatekeeperFaq: true,
  });
  assert.ok(html.includes('href="/ru/" hreflang="ru" lang="ru">Русский</a>'), "site/he/index.html: missing Russian language switcher link");

  const metaDescMatch = html.match(/<meta\s+name="description"\s+content="([^"]+)"/i);
  assert.ok(metaDescMatch, "site/he/index.html: missing meta description");
  const metaDesc = metaDescMatch[1];

  const requiredNames = [
    "הפוך על הפוך (LangOver)",
    "Kavanati (כוונתי)",
    "Punto Switcher",
    "Unfumble",
  ];
  const faq4Schema = JSON.stringify(faqSchema.mainEntity[3]);
  for (const name of requiredNames) {
    assert.ok(metaDesc.includes(name), `HE meta description missing "${name}"`);
    assert.ok(faq4Schema.includes(name), `HE JSON-LD FAQ #4 missing "${name}"`);
    assert.ok(faqSectionHtml.includes(name), `HE visible FAQ #4 missing "${name}"`);
  }

  // No em dashes in updated Hebrew meta description or FAQ section
  assert.ok(!metaDesc.includes("—") && !metaDesc.includes("&mdash;"), "HE meta description has em dash");
  assert.ok(!faqSectionHtml.includes("—") && !faqSectionHtml.includes("&mdash;"), "HE FAQ has em dash");

  // FAQ #2 accurately describes Setup.exe, WinGet, Scoop, and Linux .deb + one-line script
  const faq2Schema = JSON.stringify(faqSchema.mainEntity[1]);
  for (const term of ["Setup.exe", "WinGet", "Scoop", ".deb"]) {
    assert.ok(faq2Schema.includes(term), `HE JSON-LD FAQ #2 missing ${term}`);
    assert.ok(faqSectionHtml.includes(term), `HE visible FAQ #2 missing ${term}`);
  }

  const footerMatch = html.match(/<footer[\s\S]*?<\/footer>/);
  assert.ok(footerMatch, "site/he/index.html: missing footer");
  assert.ok(footerMatch[0].includes('href="/he/alternatives/"'), "site/he/index.html: footer missing /he/alternatives/ link");
  assert.ok(footerMatch[0].includes('href="/linux/"'), "site/he/index.html: footer missing /linux/ link");

  // Hebrew interactive demo copy includes Russian status strings and Windows note mentions Russian
  assert.ok(html.includes('midWordRu: "אמצע מילה → רוסית"'), "site/he/index.html: interactive demo copy missing midWordRu");
  assert.ok(html.includes('switchedRu: "הוחלף לרוסית"'), "site/he/index.html: interactive demo copy missing switchedRu");
  const winConfigMatch = html.match(/windows:\s*\{[\s\S]*?linux:\s*\{/);
  assert.ok(winConfigMatch, "site/he/index.html: missing OS_CONFIG.windows block");
  assert.ok(
    winConfigMatch[0].includes("עברית + אנגלית, או רוסית + אנגלית"),
    "site/he/index.html: OS_CONFIG.windows.note must mention Russian alongside English and Hebrew"
  );
});

test("site/alternatives/index.html structure, comparison table, SEO metadata, and zero em dashes", () => {
  const { html, appSchema, faqSchema, faqSectionHtml } = validateHtmlPage("site/alternatives/index.html", {
    canonical: "https://retype.uriv.me/alternatives/",
    hreflangs: {
      en: "https://retype.uriv.me/alternatives/",
      he: "https://retype.uriv.me/he/alternatives/",
      ru: "https://retype.uriv.me/ru/alternatives/",
      "x-default": "https://retype.uriv.me/alternatives/",
    },
    starCtaText: "<span>Star on GitHub</span>",
    requireMacGatekeeperFaq: true,
    forbidEmDash: true,
  });

  assert.ok(Array.isArray(appSchema.inLanguage) && appSchema.inLanguage.includes("ru"), "site/alternatives/index.html: JSON-LD inLanguage must include ru");
  assert.ok(html.includes('href="/ru/alternatives/" hreflang="ru" lang="ru">Русский</a>'), "site/alternatives/index.html: missing Russian alternatives language switcher link");
  assert.ok(html.includes("helps more people discover it"), "site/alternatives/index.html: post-download star CTA must use broadened 'more people' copy");
  assert.ok(!html.includes("bilingual typists"), "site/alternatives/index.html: stale 'bilingual typists' star CTA copy still present");
  assert.ok(html.includes("brew tap uriva/retype https://github.com/uriva/retype"), "site/alternatives/index.html: missing Homebrew Cask command");
  for (const stale of ["focuses today on English/Hebrew", "focuses on English/Hebrew", "need built-in Russian", "like Cyrillic and Arabic"]) {
    assert.ok(!html.includes(stale), `site/alternatives/index.html: stale no-Russian claim "${stale}"`);
  }

  const tableMatch = html.match(/<table class="compare-table">[\s\S]*?<\/table>/);
  assert.ok(tableMatch, "site/alternatives/index.html: missing comparison table");
  for (const tool of ["Punto Switcher", "Caramba Switcher", "RuSwitcher", "PolterType", "Keyboop", "WaySwitch", "FluentSwitcher", "Kavanati", "Boomkey", "Unfumble", "LangOver", "הפוך על הפוך"]) {
    assert.ok(tableMatch[0].includes(tool), `EN alternatives table missing ${tool}`);
  }
  const faqJson = JSON.stringify(faqSchema);
  for (const tool of ["PolterType", "Keyboop", "WaySwitch", "FluentSwitcher"]) {
    assert.ok(faqJson.includes(tool), `EN alternatives JSON-LD FAQ missing ${tool}`);
    assert.ok(faqSectionHtml.includes(tool), `EN alternatives visible FAQ missing ${tool}`);
  }
});

test("site/he/alternatives/index.html structure, Hebrew RTL comparison table, SEO metadata, and zero em dashes", () => {
  const { html, appSchema, faqSchema, faqSectionHtml } = validateHtmlPage("site/he/alternatives/index.html", {
    canonical: "https://retype.uriv.me/he/alternatives/",
    hreflangs: {
      en: "https://retype.uriv.me/alternatives/",
      he: "https://retype.uriv.me/he/alternatives/",
      ru: "https://retype.uriv.me/ru/alternatives/",
      "x-default": "https://retype.uriv.me/alternatives/",
    },
    isHebrew: true,
    starCtaText: "<span>כוכב ב-GitHub</span>",
    requireMacGatekeeperFaq: true,
    forbidEmDash: true,
  });

  assert.ok(Array.isArray(appSchema.inLanguage) && appSchema.inLanguage.includes("ru"), "site/he/alternatives/index.html: JSON-LD inLanguage must include ru");
  assert.ok(html.includes('href="/ru/alternatives/" hreflang="ru" lang="ru">Русский</a>'), "site/he/alternatives/index.html: missing Russian alternatives language switcher link");
  assert.ok(html.includes("brew tap uriva/retype https://github.com/uriva/retype"), "site/he/alternatives/index.html: missing Homebrew Cask command");
  for (const stale of ["מתמקד כיום בהחלפה אוטומטית בין עברית לאנגלית", "צריכים מהקופסה רוסית"]) {
    assert.ok(!html.includes(stale), `site/he/alternatives/index.html: stale no-Russian claim "${stale}"`);
  }

  const tableMatch = html.match(/<table class="compare-table">[\s\S]*?<\/table>/);
  assert.ok(tableMatch, "site/he/alternatives/index.html: missing comparison table");
  for (const tool of ["הפוך על הפוך", "כוונתי (Kavanati)", "Punto Switcher", "Caramba Switcher", "RuSwitcher", "PolterType", "Keyboop", "WaySwitch", "FluentSwitcher", "Unfumble", "Boomkey"]) {
    assert.ok(tableMatch[0].includes(tool), `HE alternatives table missing ${tool}`);
  }
  const faqJson = JSON.stringify(faqSchema);
  for (const tool of ["PolterType", "Keyboop", "WaySwitch", "FluentSwitcher"]) {
    assert.ok(faqJson.includes(tool), `HE alternatives JSON-LD FAQ missing ${tool}`);
    assert.ok(faqSectionHtml.includes(tool), `HE alternatives visible FAQ missing ${tool}`);
  }
});

test("site/ru/alternatives/index.html structure, Russian comparison table, SEO metadata, and zero em dashes", () => {
  const { html, appSchema, faqSchema, faqSectionHtml } = validateHtmlPage("site/ru/alternatives/index.html", {
    canonical: "https://retype.uriv.me/ru/alternatives/",
    hreflangs: {
      en: "https://retype.uriv.me/alternatives/",
      he: "https://retype.uriv.me/he/alternatives/",
      ru: "https://retype.uriv.me/ru/alternatives/",
      "x-default": "https://retype.uriv.me/alternatives/",
    },
    isRussian: true,
    starCtaText: "<span>Звезда на GitHub</span>",
    requireMacGatekeeperFaq: true,
    forbidEmDash: true,
  });

  assert.ok(Array.isArray(appSchema.inLanguage) && appSchema.inLanguage.includes("ru"), "site/ru/alternatives/index.html: JSON-LD inLanguage must include ru");
  assert.ok(html.includes('href="/alternatives/" hreflang="en" lang="en">EN</a>'), "site/ru/alternatives/index.html: missing EN alternatives language switcher link");
  assert.ok(html.includes('href="/he/alternatives/" hreflang="he" lang="he">עברית</a>'), "site/ru/alternatives/index.html: missing HE alternatives language switcher link");
  assert.ok(html.includes("brew tap uriva/retype https://github.com/uriva/retype"), "site/ru/alternatives/index.html: missing Homebrew Cask command");
  assert.ok(html.includes("scoop bucket add retype https://github.com/uriva/retype; scoop install retype"), "site/ru/alternatives/index.html: missing Windows Scoop command");
  assert.ok(html.includes('id="post-download-star"'), "site/ru/alternatives/index.html: missing #post-download-star banner");
  assert.ok(html.includes('retype test --layouts us,ru "ghbdtn [jhjij"'), "site/ru/alternatives/index.html: missing offline retype test verification note");
  assert.ok(html.includes("retype update --check") && html.includes("retype updates on"), "site/ru/alternatives/index.html: missing offline update policy details");

  const tableMatch = html.match(/<table class="compare-table">[\s\S]*?<\/table>/);
  assert.ok(tableMatch, "site/ru/alternatives/index.html: missing comparison table");
  for (const tool of ["Retype", "Punto Switcher", "Caramba Switcher", "RuSwitcher", "keyboop", "PolterType", "WaySwitch", "FluentSwitcher"]) {
    assert.ok(tableMatch[0].includes(tool), `RU alternatives table missing ${tool}`);
  }
  const faqJson = JSON.stringify(faqSchema);
  for (const tool of ["keyboop", "PolterType", "WaySwitch", "FluentSwitcher"]) {
    assert.ok(faqJson.includes(tool), `RU alternatives JSON-LD FAQ missing ${tool}`);
    assert.ok(faqSectionHtml.includes(tool), `RU alternatives visible FAQ missing ${tool}`);
  }
});

test("site/linux/index.html structure, Wayland/evdev/uinput copy, SEO metadata, and zero em dashes", () => {
  const { html, appSchema, faqSchema, faqSectionHtml } = validateHtmlPage("site/linux/index.html", {
    canonical: "https://retype.uriv.me/linux/",
    starCtaText: "<span>Star on GitHub</span>",
    forbidEmDash: true,
  });

  assert.ok(Array.isArray(appSchema.inLanguage) && appSchema.inLanguage.includes("ru"), "site/linux/index.html: JSON-LD inLanguage must include ru");
  assert.ok(html.includes('href="/ru/" hreflang="ru" lang="ru">Русский</a>'), "site/linux/index.html: missing Russian language switcher link");
  assert.ok(!html.includes("Use retype with English alone or English + Hebrew."), "site/linux/index.html: stale English/Hebrew-only copy");
  assert.ok(html.includes('id="post-download-star" class="post-dl-banner" hidden'), "site/linux/index.html: missing hidden #post-download-star banner");
  assert.ok(html.includes("helps more people discover it"), "site/linux/index.html: post-download star CTA must use broadened 'more people' copy");
  for (const term of ["Wayland", "X11", "evdev", "uinput", "xdotool", "ЙЦУКЕН", "curl -fsSL https://retype.uriv.me/install.sh | sh"]) {
    assert.ok(html.includes(term), `site/linux/index.html missing "${term}"`);
  }

  // Quick Undo FAQ parity in both JSON-LD and visible FAQ
  const faqJson = JSON.stringify(faqSchema);
  for (const term of ["Right Alt", "undo_hotkey", "session"]) {
    assert.ok(faqJson.includes(term), `site/linux/index.html JSON-LD FAQ missing Quick Undo detail "${term}"`);
    assert.ok(faqSectionHtml.includes(term), `site/linux/index.html visible FAQ missing Quick Undo detail "${term}"`);
  }
});

test("site/ru/index.html structure, scripts, metadata, comparison table, FAQs, and language switcher", () => {
  const { html, faqSchema, faqSectionHtml } = validateHtmlPage("site/ru/index.html", {
    canonical: "https://retype.uriv.me/ru/",
    hreflangs: {
      en: "https://retype.uriv.me/",
      he: "https://retype.uriv.me/he/",
      ru: "https://retype.uriv.me/ru/",
      "x-default": "https://retype.uriv.me/",
    },
    isRussian: true,
    starCtaText: "<span>Звезда на GitHub</span>",
    requireMacGatekeeperFaq: true,
  });

  // FAQ #4 parity: mentions Windows WinGet and Scoop alongside Homebrew Cask and Setup.exe in both JSON-LD and visible HTML
  const faq4Schema = JSON.stringify(faqSchema.mainEntity[3]);
  for (const term of ["Homebrew Cask", "Setup.exe", "WinGet", "Scoop"]) {
    assert.ok(faq4Schema.includes(term), `site/ru/index.html JSON-LD FAQ #4 missing "${term}"`);
    assert.ok(faqSectionHtml.includes(term), `site/ru/index.html visible FAQ #4 missing "${term}"`);
  }

  assert.ok(html.includes('href="/" hreflang="en" lang="en">EN</a>'), "site/ru/index.html: missing EN language switcher link");
  assert.ok(html.includes('href="/he/" hreflang="he" lang="he">עברית</a>'), "site/ru/index.html: missing HE language switcher link");
  const footerMatch = html.match(/<footer[\s\S]*?<\/footer>/);
  assert.ok(footerMatch, "site/ru/index.html: missing footer");
  assert.ok(footerMatch[0].includes('href="/ru/alternatives/"'), "site/ru/index.html: footer must link to /ru/alternatives/");
  const macConfigMatch = html.match(/mac:\s*\{[\s\S]*?windows:\s*\{/);
  assert.ok(macConfigMatch, "site/ru/index.html: missing OS_CONFIG.mac block");
  assert.ok(
    macConfigMatch[0].includes('cmd: "git clone https://github.com/uriva/retype.git\\ncd retype && ./install.sh\\nretype run"'),
    "site/ru/index.html: OS_CONFIG.mac.cmd must show build-from-source snippet instead of duplicating Homebrew"
  );
  assert.ok(
    html.includes('<a class="fold-cue" href="#compare"'),
    "site/ru/index.html: fold-cue link must point to #compare"
  );
  assert.ok(
    /<section\b[^>]*class="compare-section wrap"[^>]*\bid="compare"|<section\b[^>]*\bid="compare"[^>]*class="compare-section wrap"/.test(html),
    'site/ru/index.html: compare section must have id="compare"'
  );

  const tableMatch = html.match(/<table class="compare-table">[\s\S]*?<\/table>/);
  assert.ok(tableMatch, "site/ru/index.html: missing Punto/Caramba comparison table");
  for (const tool of ["Retype", "Punto Switcher", "Caramba Switcher"]) {
    assert.ok(tableMatch[0].includes(tool), `site/ru/index.html comparison table missing ${tool}`);
  }
  assert.ok(html.includes("retype update --check"), "site/ru/index.html: missing accurate manual update check info");
  assert.ok(html.includes("retype updates on"), "site/ru/index.html: missing opt-in update check info");
});

test("site/sitemap.xml covers all 10 canonical URLs with lastmod 2027-01-01", () => {
  const sitemap = fs.readFileSync(path.join(REPO_ROOT, "site/sitemap.xml"), "utf8");
  const expectedUrls = [
    "https://retype.uriv.me/",
    "https://retype.uriv.me/he/",
    "https://retype.uriv.me/ru/",
    "https://retype.uriv.me/alternatives/",
    "https://retype.uriv.me/he/alternatives/",
    "https://retype.uriv.me/ru/alternatives/",
    "https://retype.uriv.me/linux/",
    "https://retype.uriv.me/fix/",
    "https://retype.uriv.me/he/fix/",
    "https://retype.uriv.me/ru/fix/",
  ];

  const locs = [...sitemap.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1].trim());
  assert.deepEqual(locs, expectedUrls, "sitemap.xml <loc> list must match all 10 canonical URLs");

  const lastmods = [...sitemap.matchAll(/<lastmod>([^<]+)<\/lastmod>/g)].map((m) => m[1].trim());
  assert.equal(lastmods.length, 10, "sitemap.xml must include <lastmod> on all 10 URLs");
  for (const lm of lastmods) {
    assert.equal(lm, "2027-01-01", `unexpected lastmod ${lm}`);
  }

  for (const href of [
    'hreflang="ru" href="https://retype.uriv.me/ru/"',
    'hreflang="en" href="https://retype.uriv.me/alternatives/"',
    'hreflang="he" href="https://retype.uriv.me/he/alternatives/"',
    'hreflang="ru" href="https://retype.uriv.me/ru/alternatives/"',
    'hreflang="x-default" href="https://retype.uriv.me/alternatives/"',
    'hreflang="en" href="https://retype.uriv.me/fix/"',
    'hreflang="he" href="https://retype.uriv.me/he/fix/"',
    'hreflang="ru" href="https://retype.uriv.me/ru/fix/"',
    'hreflang="x-default" href="https://retype.uriv.me/fix/"',
  ]) {
    assert.ok(sitemap.includes(href), `sitemap.xml missing ${href}`);
  }
});

test("Linux .deb download button wires directly to version.json assets.linuxDeb in all 7 pages", async () => {
  const allPages = [
    "site/index.html",
    "site/he/index.html",
    "site/ru/index.html",
    "site/alternatives/index.html",
    "site/he/alternatives/index.html",
    "site/ru/alternatives/index.html",
    "site/linux/index.html",
  ];
  for (const relPath of allPages) {
    const html = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    const mainScript = scripts[scripts.length - 1][1];

    // Extract parseReleaseFromManifest + findReleaseAsset + resolveButtonAsset logic cleanly
    const mockManifest = {
      version: "0.3.20",
      tag: "v0.3.20",
      releaseUrl: "https://github.com/uriva/retype/releases/tag/v0.3.20",
      assets: {
        linuxDeb: "https://github.com/uriva/retype/releases/download/v0.3.20/retype_0.3.20_amd64.deb",
        linuxTar: "https://github.com/uriva/retype/releases/download/v0.3.20/retype-0.3.20-linux-x86_64.tar.gz",
      },
    };

    // Extract OS_CONFIG and helper functions by running them in an isolated VM with stub DOM
    const createdNodes = [];
    function makeEl(tag = "div") {
      const el = {
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        href: "",
        title: "",
        value: "",
        textContent: "",
        _innerHTML: "",
        get innerHTML() {
          return this._innerHTML;
        },
        set innerHTML(v) {
          this._innerHTML = String(v);
          if (v === "") this.children = [];
        },
        hidden: false,
        dataset: {},
        style: {},
        children: [],
        attrs: {},
        classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
        setAttribute(k, v) {
          this.attrs[k] = String(v);
        },
        removeAttribute(k) {
          delete this.attrs[k];
        },
        addEventListener() {},
        appendChild(child) {
          this.children.push(child);
          return child;
        },
        querySelector(sel) {
          if (sel === ".dl-btn-title") return (this._titleEl ||= makeEl("span"));
          if (sel === ".dl-btn-sub") return (this._subEl ||= makeEl("span"));
          return null;
        },
        getBoundingClientRect: () => ({ top: 0, bottom: 100 }),
      };
      return el;
    }

    const byId = new Map();
    const getEl = (id) => {
      if (!byId.has(id)) byId.set(id, makeEl("div"));
      return byId.get(id);
    };
    const sandbox = {
      console,
      URL,
      URLSearchParams,
      setTimeout: () => 0,
      clearTimeout: () => {},
      Promise,
      Date,
      Math,
      JSON,
      localStorage: { getItem: () => null, setItem() {} },
      sessionStorage: { getItem: () => null, setItem() {} },
      navigator: { userAgent: "Mozilla/5.0 (X11; Linux x86_64)", languages: ["en-US"] },
      window: {
        location: { search: "" },
        innerHeight: 900,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        RetypeDemoEngine: engine,
      },
      document: {
        documentElement: makeEl("html"),
        getElementById: getEl,
        querySelector: () => makeEl("meta"),
        querySelectorAll: () => [],
        addEventListener() {},
        createElement(tag) {
          const el = makeEl(tag);
          createdNodes.push(el);
          return el;
        },
      },
      fetch: async () => ({ ok: true, json: async () => mockManifest }),
    };

    vm.runInNewContext(mainScript, sandbox);
    // Flush async microtasks for loadLatestRelease() -> fetch() -> res.json() -> renderDownloadButtons()
    await new Promise((r) => setImmediate(r));
    const dlContainer = byId.get("download-buttons");
    const debBtn = dlContainer.children.find((c) => c.id === "linux-deb-btn");
    const rpmBtn = dlContainer.children.find((c) => c.id === "linux-rpm-btn");
    const quickBox = dlContainer.children.find((c) => c.className === "quick-cmd-box");
    assert.ok(debBtn, `${relPath}: linux-deb-btn not rendered on Linux tab`);
    assert.equal(debBtn.href, mockManifest.assets.linuxDeb, `${relPath}: linux-deb-btn href mismatch`);
    assert.equal(debBtn.attrs.download, "retype_0.3.20_amd64.deb");
    assert.equal(rpmBtn, undefined, `${relPath}: linux-rpm-btn must stay hidden when assets.linuxRpm is absent`);
    assert.equal(dlContainer.className, "dl-grid single", `${relPath}: single .deb button should use dl-grid single`);
    assert.ok(quickBox, `${relPath}: quick-cmd-box (curl | sh) not rendered alongside .deb button`);
  }
});

test("Linux .rpm download button renders and wires directly when version.json provides assets.linuxRpm in all 7 pages", async () => {
  const allPages = [
    "site/index.html",
    "site/he/index.html",
    "site/ru/index.html",
    "site/alternatives/index.html",
    "site/he/alternatives/index.html",
    "site/ru/alternatives/index.html",
    "site/linux/index.html",
  ];
  const mockManifestWithRpm = {
    version: "0.3.35",
    tag: "v0.3.35",
    releaseUrl: "https://github.com/uriva/retype/releases/tag/v0.3.35",
    assets: {
      linuxDeb: "https://github.com/uriva/retype/releases/download/v0.3.35/retype_0.3.35_amd64.deb",
      linuxRpm: "https://github.com/uriva/retype/releases/download/v0.3.35/retype-0.3.35-1.x86_64.rpm",
      linuxTar: "https://github.com/uriva/retype/releases/download/v0.3.35/retype-0.3.35-linux-x86_64.tar.gz",
    },
  };

  for (const relPath of allPages) {
    const html = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    const mainScript = scripts[scripts.length - 1][1];

    function makeEl(tag = "div") {
      const listeners = {};
      return {
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        href: "",
        title: "",
        value: "",
        textContent: "",
        _innerHTML: "",
        get innerHTML() {
          return this._innerHTML;
        },
        set innerHTML(v) {
          this._innerHTML = String(v);
          if (v === "") this.children = [];
        },
        hidden: false,
        dataset: {},
        style: {},
        children: [],
        attrs: {},
        listeners,
        classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
        setAttribute(k, v) {
          this.attrs[k] = String(v);
        },
        removeAttribute(k) {
          delete this.attrs[k];
        },
        addEventListener(ev, fn) {
          (listeners[ev] ||= []).push(fn);
        },
        click() {
          (listeners.click || []).forEach((fn) => fn({ target: this }));
        },
        appendChild(child) {
          this.children.push(child);
          return child;
        },
        querySelector(sel) {
          if (sel === ".dl-btn-title") return (this._titleEl ||= makeEl("span"));
          if (sel === ".dl-btn-sub") return (this._subEl ||= makeEl("span"));
          return null;
        },
        getBoundingClientRect: () => ({ top: 0, bottom: 100 }),
      };
    }

    const byId = new Map();
    const getEl = (id) => {
      if (!byId.has(id)) {
        const el = makeEl("div");
        el.id = id;
        if (id === "post-download-star" || id === "post-dl-brew") el.hidden = true;
        byId.set(id, el);
      }
      return byId.get(id);
    };
    const sandbox = {
      console,
      URL,
      URLSearchParams,
      setTimeout: () => 0,
      clearTimeout: () => {},
      Promise,
      Date,
      Math,
      JSON,
      localStorage: { getItem: () => null, setItem() {} },
      sessionStorage: { getItem: () => null, setItem() {} },
      navigator: { userAgent: "Mozilla/5.0 (X11; Linux x86_64)", languages: ["en-US"] },
      window: {
        location: { search: "" },
        innerHeight: 900,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        RetypeDemoEngine: engine,
      },
      document: {
        documentElement: makeEl("html"),
        getElementById: getEl,
        querySelector: () => makeEl("meta"),
        querySelectorAll: () => [],
        addEventListener() {},
        createElement: (tag) => makeEl(tag),
      },
      fetch: async () => ({ ok: true, json: async () => mockManifestWithRpm }),
    };

    vm.runInNewContext(mainScript, sandbox);
    await new Promise((r) => setImmediate(r));

    const dlContainer = byId.get("download-buttons");
    const debBtn = dlContainer.children.find((c) => c.id === "linux-deb-btn");
    const rpmBtn = dlContainer.children.find((c) => c.id === "linux-rpm-btn");
    const banner = byId.get("post-download-star");

    assert.ok(debBtn, `${relPath}: linux-deb-btn missing when linuxRpm is present`);
    assert.ok(rpmBtn, `${relPath}: linux-rpm-btn must render when version.json provides assets.linuxRpm`);
    assert.equal(dlContainer.className, "dl-grid", `${relPath}: .deb + .rpm buttons must render side-by-side in dl-grid`);
    assert.equal(rpmBtn.href, mockManifestWithRpm.assets.linuxRpm, `${relPath}: linux-rpm-btn href mismatch`);
    assert.equal(rpmBtn.attrs.download, "retype-0.3.35-1.x86_64.rpm");
    assert.equal(banner.hidden, true);
    rpmBtn.click();
    assert.equal(banner.hidden, false, `${relPath}: clicking linux-rpm-btn must reveal post-download star banner`);
  }
});

test("post-download GitHub Star CTA banner stays hidden initially and reveals on download/copy clicks", async () => {
  for (const [relPath, osUa, expectBrewVisibleOnDownload, expectInlineCopyBtn] of [
    ["site/index.html", "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)", false, true],
    ["site/index.html", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", false, true],
    ["site/index.html", "Mozilla/5.0 (X11; Linux x86_64)", false, true],
    ["site/he/index.html", "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)", false, true],
    ["site/he/index.html", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", false, true],
    ["site/he/index.html", "Mozilla/5.0 (X11; Linux x86_64)", false, true],
    ["site/ru/index.html", "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)", false, true],
    ["site/ru/index.html", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", false, true],
    ["site/ru/index.html", "Mozilla/5.0 (X11; Linux x86_64)", false, true],
    ["site/alternatives/index.html", "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)", false, true],
    ["site/alternatives/index.html", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", false, true],
    ["site/alternatives/index.html", "Mozilla/5.0 (X11; Linux x86_64)", false, true],
    ["site/he/alternatives/index.html", "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)", false, true],
    ["site/he/alternatives/index.html", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", false, true],
    ["site/he/alternatives/index.html", "Mozilla/5.0 (X11; Linux x86_64)", false, true],
    ["site/ru/alternatives/index.html", "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)", false, true],
    ["site/ru/alternatives/index.html", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", false, true],
    ["site/ru/alternatives/index.html", "Mozilla/5.0 (X11; Linux x86_64)", false, true],
    ["site/linux/index.html", "Mozilla/5.0 (X11; Linux x86_64)", false, true],
  ]) {
    const html = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    assert.ok(
      html.includes('id="post-download-star" class="post-dl-banner" hidden'),
      `${relPath}: post-download banner must start hidden for zero layout shift`
    );
    assert.ok(
      html.includes('id="post-dl-star-link"') && html.includes('href="https://github.com/uriva/retype"'),
      `${relPath}: missing GitHub star CTA link inside post-download banner`
    );
    if (relPath !== "site/linux/index.html") {
      assert.ok(
        html.includes("brew tap uriva/retype https://github.com/uriva/retype") &&
          html.includes("brew install --cask retype"),
        `${relPath}: missing Homebrew Cask snippet inside post-download banner`
      );
    }

    const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    const mainScript = scripts[scripts.length - 1][1];
    const byId = new Map();
    function makeEl(tag = "div") {
      const listeners = {};
      const el = {
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        href: "",
        title: "",
        value: "",
        textContent: "",
        _innerHTML: "",
        get innerHTML() {
          return this._innerHTML;
        },
        set innerHTML(v) {
          this._innerHTML = String(v);
          if (v === "") this.children = [];
        },
        hidden: false,
        dataset: {},
        style: {},
        children: [],
        attrs: {},
        listeners,
        classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
        setAttribute(k, v) {
          this.attrs[k] = String(v);
        },
        removeAttribute(k) {
          delete this.attrs[k];
        },
        addEventListener(ev, fn) {
          (listeners[ev] ||= []).push(fn);
        },
        click() {
          (listeners.click || []).forEach((fn) => fn({ target: this }));
        },
        appendChild(child) {
          this.children.push(child);
          return child;
        },
        querySelector(sel) {
          if (sel === ".dl-btn-title") return (this._titleEl ||= makeEl("span"));
          if (sel === ".dl-btn-sub") return (this._subEl ||= makeEl("span"));
          return null;
        },
        getBoundingClientRect: () => ({ top: 0, bottom: 100 }),
      };
      return el;
    }
    const getEl = (id) => {
      if (!byId.has(id)) {
        const el = makeEl("div");
        el.id = id;
        if (id === "post-download-star" || id === "post-dl-brew") el.hidden = true;
        byId.set(id, el);
      }
      return byId.get(id);
    };
    const sandbox = {
      console,
      URL,
      URLSearchParams,
      setTimeout: () => 0,
      clearTimeout: () => {},
      Promise,
      Date,
      Math,
      JSON,
      localStorage: { getItem: () => null, setItem() {} },
      sessionStorage: { getItem: () => null, setItem() {} },
      navigator: { userAgent: osUa, languages: ["en-US"], clipboard: { writeText: async () => {} } },
      window: {
        location: { search: "" },
        innerHeight: 900,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        RetypeDemoEngine: engine,
      },
      document: {
        documentElement: makeEl("html"),
        getElementById: getEl,
        querySelector: () => makeEl("meta"),
        querySelectorAll: () => [],
        addEventListener() {},
        createElement: (tag) => makeEl(tag),
      },
      fetch: async () => ({ ok: false }),
    };

    vm.runInNewContext(mainScript, sandbox);
    const banner = byId.get("post-download-star");
    const brewEl = byId.get("post-dl-brew");
    const dismissBtn = byId.get("post-dl-dismiss");
    const dlContainer = byId.get("download-buttons");

    // Initially hidden (zero layout shift)
    assert.equal(banner.hidden, true, `${relPath}: banner should remain hidden before download click`);

    // Trigger inline copy button click first when present: must reveal banner with NO duplicate Homebrew box
    const quickBox = dlContainer.children.find((c) => c.className === "quick-cmd-box");
    const quickCopyBtn = quickBox?.children.find((c) => c.className === "quick-copy-btn");
    assert.equal(Boolean(quickCopyBtn), expectInlineCopyBtn, `${relPath} (${osUa}): unexpected quick-copy-btn presence`);
    if (quickCopyBtn) {
      quickCopyBtn.click();
      assert.equal(banner.hidden, false, `${relPath} (${osUa}): banner should reveal after quick-copy-btn click`);
      if (brewEl) {
        assert.equal(brewEl.hidden, true, `${relPath} (${osUa}): #post-dl-brew must stay hidden after copy click to avoid duplicate Homebrew box`);
      }
      banner.hidden = true;
    }

    // Trigger first download button click
    const firstBtn = dlContainer.children.find((c) => c.className.includes("dl-btn"));
    assert.ok(firstBtn, `${relPath}: expected rendered .dl-btn`);
    firstBtn.click();
    assert.equal(banner.hidden, false, `${relPath}: banner should reveal after .dl-btn click`);
    if (brewEl) {
      assert.equal(
        brewEl.hidden,
        !expectBrewVisibleOnDownload,
        `${relPath} (${osUa}): unexpected Homebrew snippet visibility on download click`
      );
    }

    // Dismiss hides banner and keeps it dismissed
    dismissBtn.click();
    assert.equal(banner.hidden, true, `${relPath}: banner should hide after dismiss click`);
    firstBtn.click();
    assert.equal(banner.hidden, true, `${relPath}: banner should stay hidden after dismiss`);
  }
});

test("macOS Homebrew Cask one-liner and Gatekeeper xattr note render visibly on macOS tab", async () => {
  const macPages = [
    { relPath: "site/index.html", allowPhrase: "Allow Anyway", expectedAriaLabel: "Install via Homebrew", expectXattrCopy: true },
    { relPath: "site/he/index.html", allowPhrase: "Allow Anyway", expectedAriaLabel: "התקנה דרך Homebrew", expectXattrCopy: true },
    { relPath: "site/ru/index.html", allowPhrase: "Всё равно открыть", expectedAriaLabel: "Установка через Homebrew", expectXattrCopy: true },
    { relPath: "site/alternatives/index.html", allowPhrase: "Allow Anyway", expectedAriaLabel: "Install via Homebrew", expectXattrCopy: true },
    { relPath: "site/he/alternatives/index.html", allowPhrase: "Allow Anyway", expectedAriaLabel: "התקנה דרך Homebrew", expectXattrCopy: true },
    { relPath: "site/ru/alternatives/index.html", allowPhrase: "Всё равно открыть", expectedAriaLabel: "Установка через Homebrew", expectXattrCopy: true },
  ];
  for (const { relPath, allowPhrase, expectedAriaLabel, expectXattrCopy } of macPages) {
    const html = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    const mainScript = scripts[scripts.length - 1][1];
    const byId = new Map();
    function makeEl(tag = "div") {
      const listeners = {};
      return {
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        href: "",
        title: "",
        value: "",
        textContent: "",
        _innerHTML: "",
        get innerHTML() {
          return this._innerHTML;
        },
        set innerHTML(v) {
          this._innerHTML = String(v);
          if (v === "") this.children = [];
        },
        hidden: false,
        dataset: {},
        style: {},
        children: [],
        attrs: {},
        listeners,
        classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
        setAttribute(k, v) {
          this.attrs[k] = String(v);
        },
        removeAttribute(k) {
          delete this.attrs[k];
        },
        addEventListener(ev, fn) {
          (listeners[ev] ||= []).push(fn);
        },
        appendChild(child) {
          this.children.push(child);
          return child;
        },
        querySelector(sel) {
          if (sel === ".dl-btn-title") return (this._titleEl ||= makeEl("span"));
          if (sel === ".dl-btn-sub") return (this._subEl ||= makeEl("span"));
          return null;
        },
        getBoundingClientRect: () => ({ top: 0, bottom: 100 }),
      };
    }
    const getEl = (id) => {
      if (!byId.has(id)) {
        const el = makeEl("div");
        el.id = id;
        byId.set(id, el);
      }
      return byId.get(id);
    };
    const copied = [];
    const sandbox = {
      console,
      URL,
      URLSearchParams,
      setTimeout: () => 0,
      clearTimeout: () => {},
      Promise,
      Date,
      Math,
      JSON,
      localStorage: { getItem: () => null, setItem() {} },
      sessionStorage: { getItem: () => null, setItem() {} },
      navigator: {
        userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)",
        languages: ["en-US"],
        clipboard: {
          writeText: async (txt) => {
            copied.push(txt);
          },
        },
      },
      window: {
        location: { search: "" },
        innerHeight: 900,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        RetypeDemoEngine: engine,
      },
      document: {
        documentElement: makeEl("html"),
        getElementById: getEl,
        querySelector: () => makeEl("meta"),
        querySelectorAll: () => [],
        addEventListener() {},
        createElement: (tag) => makeEl(tag),
      },
      fetch: async () => ({ ok: false }),
    };

    vm.runInNewContext(mainScript, sandbox);
    const dlContainer = byId.get("download-buttons");
    const firstOpenNote = byId.get("first-open-note");
    const dlBtns = dlContainer.children.filter((c) => c.className.includes("dl-btn"));
    const brewBox = dlContainer.children.find((c) => c.className === "quick-cmd-box");
    assert.equal(dlBtns.length, 2, `${relPath}: expected Apple Silicon + Intel .dmg buttons`);
    assert.equal(dlContainer.className, "dl-grid", `${relPath}: 2 macOS .dmg buttons must stay side-by-side in dl-grid`);
    assert.ok(brewBox, `${relPath}: expected visible Homebrew quick-cmd-box on macOS tab`);
    const brewCode = brewBox.children.find((c) => c.className.includes("quick-cmd-code"));
    assert.equal(
      brewCode?.textContent,
      "brew tap uriva/retype https://github.com/uriva/retype && brew install --cask retype",
      `${relPath}: unexpected Homebrew Cask command`
    );
    if (expectedAriaLabel) {
      assert.equal(
        brewBox.attrs["aria-label"],
        expectedAriaLabel,
        `${relPath}: expected localized aria-label on Homebrew quick-cmd-box`
      );
    }
    assert.ok(
      firstOpenNote.innerHTML.includes("xattr -cr /Applications/Retype.app") &&
        firstOpenNote.innerHTML.includes("Open Anyway") &&
        firstOpenNote.innerHTML.includes("Allow Anyway") &&
        firstOpenNote.innerHTML.includes(allowPhrase),
      `${relPath}: macOS firstOpenHtml must surface xattr -cr /Applications/Retype.app alongside Open Anyway, Allow Anyway, and ${allowPhrase}`
    );
    if (expectXattrCopy) {
      assert.ok(
        firstOpenNote.innerHTML.includes('class="inline-copy-btn"') &&
          firstOpenNote.innerHTML.includes('data-copy="xattr -cr /Applications/Retype.app"'),
        `${relPath}: macOS #first-open-note must include one-click copy button for xattr -cr /Applications/Retype.app`
      );
      const fakeCopyBtn = {
        dataset: { copy: "xattr -cr /Applications/Retype.app" },
        textContent: "Copy",
        closest(sel) {
          return sel === ".inline-copy-btn[data-copy]" ? this : null;
        },
      };
      (firstOpenNote.listeners.click || []).forEach((fn) => fn({ target: fakeCopyBtn }));
      assert.ok(
        copied.includes("xattr -cr /Applications/Retype.app"),
        `${relPath}: clicking inline xattr copy button must copy xattr -cr /Applications/Retype.app`
      );
    }
  }
});

test("OS-aware #verify-note and Windows update command stay accurate across macOS, Windows, and Linux tabs", () => {
  const pages = [
    {
      relPath: "site/index.html",
      macCmd: 'retype test "definately wroks teh akuo"',
      macDmgCmd: '/Applications/Retype.app/Contents/MacOS/Retype test "definately wroks teh akuo"',
      winCmd: 'retype.exe test "definately wroks teh akuo"',
      linuxCmd: 'retype test "definately wroks teh akuo"',
      wingetAriaLabel: "Install via WinGet",
      scoopAriaLabel: "Install via Scoop",
    },
    {
      relPath: "site/he/index.html",
      macCmd: 'retype test "definately wroks teh akuo"',
      macDmgCmd: '/Applications/Retype.app/Contents/MacOS/Retype test "definately wroks teh akuo"',
      winCmd: 'retype.exe test "definately wroks teh akuo"',
      linuxCmd: 'retype test "definately wroks teh akuo"',
      wingetAriaLabel: "התקנה דרך WinGet",
      scoopAriaLabel: "התקנה דרך Scoop",
    },
    {
      relPath: "site/ru/index.html",
      macCmd: 'retype test --layouts us,ru "ghbdtn [jhjij"',
      macDmgCmd: '/Applications/Retype.app/Contents/MacOS/Retype test --layouts us,ru "ghbdtn [jhjij"',
      winCmd: 'retype.exe test --layouts us,ru "ghbdtn [jhjij"',
      linuxCmd: 'retype test --layouts us,ru "ghbdtn [jhjij"',
      wingetAriaLabel: "Установка через WinGet",
      scoopAriaLabel: "Установка через Scoop",
    },
    {
      relPath: "site/ru/alternatives/index.html",
      macCmd: 'retype test --layouts us,ru "ghbdtn [jhjij"',
      macDmgCmd: '/Applications/Retype.app/Contents/MacOS/Retype test --layouts us,ru "ghbdtn [jhjij"',
      winCmd: 'retype.exe test --layouts us,ru "ghbdtn [jhjij"',
      linuxCmd: 'retype test --layouts us,ru "ghbdtn [jhjij"',
      wingetAriaLabel: "Установка через WinGet",
      scoopAriaLabel: "Установка через Scoop",
    },
  ];

  for (const spec of pages) {
    const html = fs.readFileSync(path.join(REPO_ROOT, spec.relPath), "utf8");
    const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    const mainScript = scripts[scripts.length - 1][1];
    const byId = new Map();
    function makeEl(tag = "div") {
      const listeners = {};
      return {
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        href: "",
        title: "",
        value: "",
        textContent: "",
        _innerHTML: "",
        get innerHTML() {
          return this._innerHTML;
        },
        set innerHTML(v) {
          this._innerHTML = String(v);
          if (v === "") this.children = [];
        },
        hidden: false,
        dataset: {},
        style: {},
        children: [],
        attrs: {},
        listeners,
        classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
        setAttribute(k, v) {
          this.attrs[k] = String(v);
        },
        removeAttribute(k) {
          delete this.attrs[k];
        },
        addEventListener(ev, fn) {
          (listeners[ev] ||= []).push(fn);
        },
        click() {
          (listeners.click || []).forEach((fn) => fn({ target: this }));
        },
        appendChild(child) {
          this.children.push(child);
          return child;
        },
        querySelector(sel) {
          if (sel === ".dl-btn-title") return (this._titleEl ||= makeEl("span"));
          if (sel === ".dl-btn-sub") return (this._subEl ||= makeEl("span"));
          return null;
        },
        getBoundingClientRect: () => ({ top: 0, bottom: 100 }),
      };
    }
    const osTabs = ["mac", "windows", "linux"].map((os) => {
      const tab = makeEl("button");
      tab.dataset.os = os;
      return tab;
    });
    const getEl = (id) => {
      if (!byId.has(id)) {
        const el = makeEl("div");
        el.id = id;
        byId.set(id, el);
      }
      return byId.get(id);
    };
    const copied = [];
    const sandbox = {
      console,
      URL,
      URLSearchParams,
      setTimeout: () => 0,
      clearTimeout: () => {},
      Promise,
      Date,
      Math,
      JSON,
      localStorage: { getItem: () => null, setItem() {} },
      sessionStorage: { getItem: () => null, setItem() {} },
      navigator: {
        userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)",
        languages: ["en-US"],
        clipboard: {
          writeText: async (txt) => {
            copied.push(txt);
          },
        },
      },
      window: {
        location: { search: "" },
        innerHeight: 900,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        RetypeDemoEngine: engine,
      },
      document: {
        documentElement: makeEl("html"),
        getElementById: getEl,
        querySelector: () => makeEl("meta"),
        querySelectorAll: (sel) => (sel === ".os-tab" ? osTabs : []),
        addEventListener() {},
        createElement: (tag) => makeEl(tag),
      },
      fetch: async () => ({ ok: false }),
    };

    vm.runInNewContext(mainScript, sandbox);
    const verifyNote = byId.get("verify-note");
    const updateEl = byId.get("install-update");
    const uninstallEl = byId.get("install-uninstall");

    // macOS tab (initial)
    assert.equal(verifyNote.hidden, false, `${spec.relPath}: macOS #verify-note should be visible`);
    assert.ok(verifyNote.innerHTML.includes("Accessibility"), `${spec.relPath}: macOS #verify-note should mention Accessibility`);
    assert.ok(verifyNote.innerHTML.includes(spec.macCmd), `${spec.relPath}: macOS #verify-note missing Homebrew command`);
    assert.ok(verifyNote.innerHTML.includes(spec.macDmgCmd), `${spec.relPath}: macOS #verify-note missing .dmg CLI path`);
    assert.equal(
      updateEl.textContent,
      "brew upgrade --cask retype",
      `${spec.relPath}: macOS update command must show brew upgrade --cask retype`
    );
    assert.equal(
      uninstallEl.textContent,
      "brew uninstall --cask retype",
      `${spec.relPath}: macOS uninstall command must show brew uninstall --cask retype`
    );

    // Windows tab
    osTabs[1].click();
    assert.equal(verifyNote.hidden, false, `${spec.relPath}: Windows #verify-note should be visible`);
    assert.ok(!verifyNote.innerHTML.includes("Accessibility"), `${spec.relPath}: Windows #verify-note must not mention macOS Accessibility`);
    assert.ok(verifyNote.innerHTML.includes(spec.winCmd), `${spec.relPath}: Windows #verify-note missing Windows test command`);
    assert.equal(
      updateEl.textContent,
      "winget upgrade UriValevski.Retype",
      `${spec.relPath}: Windows update command must show winget upgrade UriValevski.Retype`
    );
    assert.equal(
      uninstallEl.textContent,
      "winget uninstall UriValevski.Retype",
      `${spec.relPath}: Windows uninstall command must show winget uninstall UriValevski.Retype`
    );
    const winDlContainer = byId.get("download-buttons");
    const winBoxes = winDlContainer.children.filter((c) => c.className === "quick-cmd-box");
    assert.equal(winBoxes.length, 2, `${spec.relPath}: expected WinGet + Scoop quick-cmd-box elements on Windows tab`);
    const [wingetBox, scoopBox] = winBoxes;
    assert.equal(
      wingetBox.children.find((c) => c.className.includes("quick-cmd-code"))?.textContent,
      "winget install UriValevski.Retype",
      `${spec.relPath}: unexpected WinGet install command`
    );
    assert.equal(
      wingetBox.attrs["aria-label"],
      spec.wingetAriaLabel,
      `${spec.relPath}: unexpected aria-label on WinGet quick-cmd-box`
    );
    assert.equal(
      scoopBox.children.find((c) => c.className.includes("quick-cmd-code"))?.textContent,
      "scoop bucket add retype https://github.com/uriva/retype; scoop install retype",
      `${spec.relPath}: unexpected Scoop install command`
    );
    assert.equal(
      scoopBox.attrs["aria-label"],
      spec.scoopAriaLabel,
      `${spec.relPath}: unexpected aria-label on Scoop quick-cmd-box`
    );
    wingetBox.children.find((c) => c.className === "quick-copy-btn")?.click();
    scoopBox.children.find((c) => c.className === "quick-copy-btn")?.click();
    assert.deepEqual(
      copied,
      [
        "winget install UriValevski.Retype",
        "scoop bucket add retype https://github.com/uriva/retype; scoop install retype",
      ],
      `${spec.relPath}: clicking WinGet and Scoop copy buttons must copy their respective commands`
    );

    // Linux tab
    osTabs[2].click();
    assert.equal(verifyNote.hidden, false, `${spec.relPath}: Linux #verify-note should be visible`);
    assert.ok(!verifyNote.innerHTML.includes("Accessibility"), `${spec.relPath}: Linux #verify-note must not mention macOS Accessibility`);
    assert.ok(verifyNote.innerHTML.includes(spec.linuxCmd), `${spec.relPath}: Linux #verify-note missing Linux test command`);
  }
});

test("README.md, README.ru.md, and SECURITY.md clarify macOS Homebrew vs .dmg CLI paths for retype test", () => {
  for (const relPath of ["README.md", "README.ru.md", "SECURITY.md"]) {
    const text = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    assert.ok(
      text.includes("/Applications/Retype.app/Contents/MacOS/Retype test"),
      `${relPath}: missing .dmg CLI path clarification for retype test`
    );
  }
});

test("README.md Quick Install exposes Homebrew Cask inline and reflects EN/HE/RU pre-warming", () => {
  const readme = fs.readFileSync(path.join(REPO_ROOT, "README.md"), "utf8");
  const quickInstallMatch = readme.match(/## Quick Install[\s\S]*?## Security & Privacy/);
  assert.ok(quickInstallMatch, "README.md: missing Quick Install section");
  assert.ok(
    quickInstallMatch[0].includes("`brew tap uriva/retype https://github.com/uriva/retype && brew install --cask retype`"),
    "README.md: Quick Install table must show inline Homebrew Cask command"
  );
  assert.ok(
    quickInstallMatch[0].includes("xattr -cr /Applications/Retype.app") &&
      quickInstallMatch[0].includes("#macos-apple-silicon--intel"),
    "README.md: Quick Install must surface macOS Gatekeeper xattr note linking to macOS setup notes"
  );
  for (const tool of ["RuSwitcher", "Boomkey", "Unfumble", "Punto Switcher"]) {
    assert.ok(
      readme.includes(`| **${tool}** |`),
      `README.md: inline comparison table missing ${tool}`
    );
  }
  assert.ok(
    readme.includes("starring the repo on GitHub"),
    "README.md: missing GitHub star note"
  );
  assert.ok(
    readme.includes("English, Hebrew, and Russian prefix indexes"),
    "README.md: startup pre-warming line must reflect English, Hebrew, and Russian"
  );
});

test("README.ru.md embeds docs/demo.gif and includes macOS Gatekeeper note and GitHub star CTA", () => {
  const readmeRu = fs.readFileSync(path.join(REPO_ROOT, "README.ru.md"), "utf8");
  assert.ok(readmeRu.includes("(docs/demo.gif)"), "README.ru.md: missing docs/demo.gif embed");
  const quickInstallMatch = readmeRu.match(/## Быстрая установка[\s\S]*?## Почему Retype/);
  assert.ok(quickInstallMatch, "README.ru.md: missing Quick Install section");
  assert.ok(
    quickInstallMatch[0].includes("xattr -cr /Applications/Retype.app"),
    "README.ru.md: Quick Install must include macOS Gatekeeper xattr note"
  );
  assert.ok(
    readmeRu.includes("поставьте звезду репозиторию на GitHub"),
    "README.ru.md: missing GitHub star note"
  );
});

test("bucket/retype.json Scoop manifest and README Scoop install instructions stay valid", () => {
  const manifestPath = path.join(REPO_ROOT, "bucket/retype.json");
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  assert.match(manifest.version, /^\d+\.\d+\.\d+$/, "bucket/retype.json: invalid semver version");
  assert.equal(manifest.license, "MIT");
  assert.equal(manifest.homepage, "https://retype.uriv.me/");
  assert.equal(manifest.bin, "retype.exe");
  assert.deepEqual(manifest.shortcuts, [["retype.exe", "Retype"]]);
  const arch64 = manifest.architecture?.["64bit"];
  assert.ok(arch64, "bucket/retype.json: missing architecture.64bit");
  assert.equal(
    arch64.url,
    `https://github.com/uriva/retype/releases/download/v${manifest.version}/Retype-${manifest.version}-windows-x64.zip`
  );
  assert.equal(arch64.extract_dir, `Retype-${manifest.version}-windows-x64`);
  assert.match(arch64.hash, /^[0-9a-f]{64}$/, "bucket/retype.json: hash must be 64-char hex SHA256");
  assert.ok(
    Array.isArray(manifest.notes) && manifest.notes.some((line) => line.includes('retype test "definately wroks teh akuo"')),
    "bucket/retype.json: notes must mention offline retype test command"
  );

  for (const relPath of ["README.md", "README.ru.md"]) {
    const text = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    assert.ok(
      text.includes("winget install UriValevski.Retype") &&
        text.includes("winget upgrade UriValevski.Retype") &&
        text.includes("winget uninstall UriValevski.Retype"),
      `${relPath}: missing Windows WinGet install/upgrade/uninstall instructions`
    );
    assert.ok(
      text.includes("scoop bucket add retype https://github.com/uriva/retype") &&
        text.includes("scoop install retype"),
      `${relPath}: missing Windows Scoop install instructions`
    );
  }
});

test("Watch-mode Try-it CTA switches cleanly into interactive sandbox and runs samples on EN, HE, and RU pages", () => {
  const pages = [
    {
      relPath: "site/index.html",
      samples: ["akuo ", "ghbdtn "],
      firstSample: "akuo ",
      expectedFirstChar: "a",
    },
    {
      relPath: "site/he/index.html",
      samples: ["akuo ", "יקךךם "],
      firstSample: "akuo ",
      expectedFirstChar: "a",
    },
    {
      relPath: "site/ru/index.html",
      samples: ["ghbdtn ", "руддщ "],
      firstSample: "ghbdtn ",
      expectedFirstChar: "g",
    },
  ];

  for (const spec of pages) {
    const html = fs.readFileSync(path.join(REPO_ROOT, spec.relPath), "utf8");
    assert.ok(html.includes('class="watch-try-cta"'), `${spec.relPath}: missing .watch-try-cta bar`);
    assert.ok(html.includes('id="watch-open-try-btn"'), `${spec.relPath}: missing #watch-open-try-btn`);
    for (const sample of spec.samples) {
      assert.ok(
        html.includes(`data-watch-sample="${sample}"`),
        `${spec.relPath}: missing watch sample pill for ${JSON.stringify(sample)}`
      );
    }

    const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    const mainScript = scripts[scripts.length - 1][1];
    const byId = new Map();
    function makeEl(tag = "div") {
      const listeners = {};
      return {
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        href: "",
        title: "",
        value: "",
        selectionStart: 0,
        textContent: "",
        innerHTML: "",
        hidden: false,
        dataset: {},
        style: {},
        children: [],
        attrs: {},
        listeners,
        classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
        setAttribute(k, v) {
          this.attrs[k] = String(v);
        },
        removeAttribute(k) {
          delete this.attrs[k];
        },
        addEventListener(ev, fn) {
          (listeners[ev] ||= []).push(fn);
        },
        click() {
          (listeners.click || []).forEach((fn) => fn({ target: this }));
        },
        focus() {
          this.focused = true;
        },
        setSelectionRange(pos) {
          this.selectionStart = pos;
        },
        appendChild(child) {
          this.children.push(child);
          return child;
        },
        querySelector(sel) {
          if (sel === ".dl-btn-title") return (this._titleEl ||= makeEl("span"));
          if (sel === ".dl-btn-sub") return (this._subEl ||= makeEl("span"));
          return null;
        },
        getBoundingClientRect: () => ({ top: 0, bottom: 100 }),
      };
    }
    const getEl = (id) => {
      if (!byId.has(id)) {
        const el = makeEl("div");
        el.id = id;
        if (id === "demo-try-panel") el.hidden = true;
        byId.set(id, el);
      }
      return byId.get(id);
    };
    const watchSamplePill = makeEl("button");
    watchSamplePill.dataset.watchSample = spec.firstSample;
    const sandbox = {
      console,
      URL,
      URLSearchParams,
      setTimeout: () => 0,
      clearTimeout: () => {},
      Promise,
      Date,
      Math,
      JSON,
      localStorage: { getItem: () => null, setItem() {} },
      sessionStorage: { getItem: () => null, setItem() {} },
      navigator: { userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)", languages: ["en-US"] },
      window: {
        location: { search: "" },
        innerHeight: 900,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        RetypeDemoEngine: engine,
      },
      document: {
        documentElement: makeEl("html"),
        getElementById: getEl,
        querySelector: () => makeEl("meta"),
        querySelectorAll: (sel) => (sel === "[data-watch-sample]" ? [watchSamplePill] : []),
        addEventListener() {},
        createElement: (tag) => makeEl(tag),
      },
      fetch: async () => ({ ok: false }),
    };

    vm.runInNewContext(mainScript, sandbox);
    const watchPanel = byId.get("demo-watch-panel");
    const tryPanel = byId.get("demo-try-panel");
    const openBtn = byId.get("watch-open-try-btn");
    const tryInput = byId.get("try-input");

    // Starts in Watch mode (instant visual punch)
    assert.equal(watchPanel.hidden, false, `${spec.relPath}: Watch panel must be visible on initial load`);
    assert.equal(tryPanel.hidden, true, `${spec.relPath}: Try panel must be hidden on initial load`);

    // Clicking open sandbox button switches to Try mode and focuses textarea
    openBtn.click();
    assert.equal(watchPanel.hidden, true, `${spec.relPath}: Watch panel should hide after clicking Open sandbox`);
    assert.equal(tryPanel.hidden, false, `${spec.relPath}: Try panel should reveal after clicking Open sandbox`);
    assert.equal(tryInput.focused, true, `${spec.relPath}: Try input should focus after clicking Open sandbox`);

    // Clicking a Watch sample pill switches to Try mode and starts typing sample
    watchPanel.hidden = false;
    tryPanel.hidden = true;
    tryInput.value = "";
    watchSamplePill.click();
    assert.equal(watchPanel.hidden, true, `${spec.relPath}: Watch panel should hide after clicking sample pill`);
    assert.equal(tryPanel.hidden, false, `${spec.relPath}: Try panel should reveal after clicking sample pill`);
    assert.equal(
      tryInput.value,
      spec.expectedFirstChar,
      `${spec.relPath}: clicking watch sample pill should begin typing sample into #try-input`
    );
  }
});

test("OG and GitHub social preview PNG assets exist with exact dimensions, and README.ru.md parity stays in sync", () => {
  const pngSpecs = [
    ["site/og.png", 1200, 630],
    ["site/og-ru.png", 1200, 630],
    ["docs/github-social-preview.png", 1280, 640],
  ];
  const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  for (const [relPath, expectedW, expectedH] of pngSpecs) {
    const buf = fs.readFileSync(path.join(REPO_ROOT, relPath));
    assert.ok(buf.length > 1000 && buf.subarray(0, 8).equals(PNG_SIG), `${relPath}: must be a valid PNG file`);
    const width = buf.readUInt32BE(16);
    const height = buf.readUInt32BE(20);
    assert.equal(width, expectedW, `${relPath}: expected width ${expectedW}, got ${width}`);
    assert.equal(height, expectedH, `${relPath}: expected height ${expectedH}, got ${height}`);
  }

  const readmeRu = fs.readFileSync(path.join(REPO_ROOT, "README.ru.md"), "utf8");
  assert.ok(
    readmeRu.includes("| **macOS 12+ (Apple Silicon и Intel)** |"),
    "README.ru.md: Quick Install table must specify macOS 12+"
  );
  assert.ok(
    readmeRu.includes("https://retype.uriv.me/ru/?demo=try"),
    "README.ru.md: top sandbox link must point to https://retype.uriv.me/ru/?demo=try"
  );
});

test("alternatives pages use xattr -cr ./retype for .tar.gz fallback and expose Windows WinGet + Scoop parity", async () => {
  const altPages = [
    {
      relPath: "site/alternatives/index.html",
      wingetAriaLabel: "Install via WinGet",
      scoopAriaLabel: "Install via Scoop",
      expectInlineFallbackCopy: false,
    },
    {
      relPath: "site/he/alternatives/index.html",
      wingetAriaLabel: "התקנה דרך WinGet",
      scoopAriaLabel: "התקנה דרך Scoop",
      expectInlineFallbackCopy: true,
    },
    {
      relPath: "site/ru/alternatives/index.html",
      wingetAriaLabel: "Установка через WinGet",
      scoopAriaLabel: "Установка через Scoop",
      expectInlineFallbackCopy: true,
    },
  ];
  const tarOnlyManifest = {
    version: "0.3.29",
    tag: "v0.3.29",
    releaseUrl: "https://github.com/uriva/retype/releases/tag/v0.3.29",
    assets: {
      macArm64Tar: "https://github.com/uriva/retype/releases/download/v0.3.29/Retype-0.3.29-macos-arm64.tar.gz",
      macX64Tar: "https://github.com/uriva/retype/releases/download/v0.3.29/Retype-0.3.29-macos-x64.tar.gz",
    },
  };

  for (const spec of altPages) {
    const html = fs.readFileSync(path.join(REPO_ROOT, spec.relPath), "utf8");
    const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    const mainScript = scripts[scripts.length - 1][1];
    const byId = new Map();
    function makeEl(tag = "div") {
      const listeners = {};
      return {
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        href: "",
        title: "",
        value: "",
        textContent: "",
        _innerHTML: "",
        get innerHTML() {
          return this._innerHTML;
        },
        set innerHTML(v) {
          this._innerHTML = String(v);
          if (v === "") this.children = [];
        },
        hidden: false,
        dataset: {},
        style: {},
        children: [],
        attrs: {},
        listeners,
        classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
        setAttribute(k, v) {
          this.attrs[k] = String(v);
        },
        removeAttribute(k) {
          delete this.attrs[k];
        },
        addEventListener(ev, fn) {
          (listeners[ev] ||= []).push(fn);
        },
        click() {
          (listeners.click || []).forEach((fn) => fn({ target: this }));
        },
        appendChild(child) {
          this.children.push(child);
          return child;
        },
        querySelector(sel) {
          if (sel === ".dl-btn-title") return (this._titleEl ||= makeEl("span"));
          if (sel === ".dl-btn-sub") return (this._subEl ||= makeEl("span"));
          return null;
        },
        getBoundingClientRect: () => ({ top: 0, bottom: 100 }),
      };
    }
    const osTabs = ["mac", "windows", "linux"].map((os) => {
      const tab = makeEl("button");
      tab.dataset.os = os;
      return tab;
    });
    const getEl = (id) => {
      if (!byId.has(id)) {
        const el = makeEl("div");
        el.id = id;
        byId.set(id, el);
      }
      return byId.get(id);
    };
    const copied = [];
    const sandbox = {
      console,
      URL,
      URLSearchParams,
      setTimeout: () => 0,
      clearTimeout: () => {},
      Promise,
      Date,
      Math,
      JSON,
      localStorage: { getItem: () => null, setItem() {} },
      sessionStorage: { getItem: () => null, setItem() {} },
      navigator: {
        userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)",
        languages: ["en-US"],
        clipboard: {
          writeText: async (txt) => {
            copied.push(txt);
          },
        },
      },
      window: {
        location: { search: "" },
        innerHeight: 900,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        RetypeDemoEngine: engine,
      },
      document: {
        documentElement: makeEl("html"),
        getElementById: getEl,
        querySelector: () => makeEl("meta"),
        querySelectorAll: (sel) => (sel === ".os-tab" ? osTabs : []),
        addEventListener() {},
        createElement: (tag) => makeEl(tag),
      },
      fetch: async () => ({ ok: true, json: async () => tarOnlyManifest }),
    };

    vm.runInNewContext(mainScript, sandbox);
    await new Promise((r) => setImmediate(r));

    // macOS .tar.gz fallback must use xattr -cr ./retype (not /Applications/Retype.app)
    const firstOpenNote = byId.get("first-open-note");
    assert.ok(
      firstOpenNote.innerHTML.includes("xattr -cr ./retype"),
      `${spec.relPath}: .tar.gz fallback must reference xattr -cr ./retype`
    );
    assert.ok(
      !firstOpenNote.innerHTML.includes("xattr -cr /Applications/Retype.app"),
      `${spec.relPath}: .tar.gz fallback must not reference xattr -cr /Applications/Retype.app`
    );
    if (spec.expectInlineFallbackCopy) {
      assert.ok(
        firstOpenNote.innerHTML.includes('data-copy="xattr -cr ./retype"'),
        `${spec.relPath}: .tar.gz fallback inline copy button must copy xattr -cr ./retype`
      );
    }

    // Windows tab must expose WinGet (primary) + Scoop parity matching main landing pages
    osTabs[1].click();
    const winDlContainer = byId.get("download-buttons");
    const winBoxes = winDlContainer.children.filter((c) => c.className === "quick-cmd-box");
    assert.equal(winBoxes.length, 2, `${spec.relPath}: expected WinGet + Scoop quick-cmd-box elements on Windows tab`);
    const [wingetBox, scoopBox] = winBoxes;
    assert.equal(
      wingetBox.children.find((c) => c.className.includes("quick-cmd-code"))?.textContent,
      "winget install UriValevski.Retype",
      `${spec.relPath}: unexpected WinGet install command`
    );
    assert.equal(
      wingetBox.attrs["aria-label"],
      spec.wingetAriaLabel,
      `${spec.relPath}: unexpected aria-label on WinGet quick-cmd-box`
    );
    assert.equal(
      scoopBox.children.find((c) => c.className.includes("quick-cmd-code"))?.textContent,
      "scoop bucket add retype https://github.com/uriva/retype; scoop install retype",
      `${spec.relPath}: unexpected Scoop install command`
    );
    assert.equal(
      scoopBox.attrs["aria-label"],
      spec.scoopAriaLabel,
      `${spec.relPath}: unexpected aria-label on Scoop quick-cmd-box`
    );
    wingetBox.children.find((c) => c.className === "quick-copy-btn")?.click();
    scoopBox.children.find((c) => c.className === "quick-copy-btn")?.click();
    assert.deepEqual(
      copied,
      [
        "winget install UriValevski.Retype",
        "scoop bucket add retype https://github.com/uriva/retype; scoop install retype",
      ],
      `${spec.relPath}: clicking WinGet and Scoop copy buttons must copy their respective commands`
    );
    const noteEl = byId.get("install-note");
    assert.ok(
      noteEl.textContent.includes("winget upgrade UriValevski.Retype") &&
        noteEl.textContent.includes("winget uninstall UriValevski.Retype") &&
        noteEl.textContent.includes("scoop update retype") &&
        noteEl.textContent.includes("scoop uninstall retype"),
      `${spec.relPath}: Windows #install-note must mention WinGet and Scoop update/uninstall commands`
    );
  }
});

test("Casks/retype.rb, READMEs, site pages, and release workflow stay in sync on macOS Gatekeeper/Accessibility and Scoop", () => {
  const cask = fs.readFileSync(path.join(REPO_ROOT, "Casks/retype.rb"), "utf8");
  assert.ok(cask.includes("xattr -cr #{appdir}/Retype.app"), "Casks/retype.rb: caveats must use #{appdir}/Retype.app");
  assert.ok(!cask.includes("/Applications/Retype.app"), "Casks/retype.rb: must not hardcode /Applications/Retype.app");
  assert.ok(
    cask.includes("Open Anyway") && cask.includes("Allow Anyway"),
    "Casks/retype.rb: caveats must mention both Open Anyway (Sequoia) and Allow Anyway"
  );
  assert.ok(
    cask.includes("⇄ !") && cask.includes("Accessibility"),
    "Casks/retype.rb: caveats must mention toggling Accessibility if menu bar shows ⇄ ! after upgrade"
  );

  for (const relPath of [
    "README.md",
    "README.ru.md",
    "site/index.html",
    "site/he/index.html",
    "site/ru/index.html",
    "site/alternatives/index.html",
    "site/he/alternatives/index.html",
    "site/ru/alternatives/index.html",
    ".github/workflows/release.yml",
  ]) {
    const text = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    assert.ok(
      text.includes("Open Anyway") && text.includes("Allow Anyway"),
      `${relPath}: must mention both Open Anyway (Sequoia) and Allow Anyway`
    );
    assert.ok(
      text.includes("⇄ !") && text.includes("Accessibility"),
      `${relPath}: must mention toggling Accessibility if menu bar shows ⇄ ! after upgrading an unsigned build`
    );
  }

  for (const relPath of ["README.md", "site/index.html"]) {
    const text = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    assert.ok(
      text.includes("macOS 12 Monterey or later"),
      `${relPath}: must document macOS 12 Monterey or later requirement matching Casks/retype.rb`
    );
  }

  const releaseWorkflow = fs.readFileSync(path.join(REPO_ROOT, ".github/workflows/release.yml"), "utf8");
  assert.ok(
    releaseWorkflow.includes("scoop bucket add retype https://github.com/uriva/retype; scoop install retype"),
    ".github/workflows/release.yml: release notes template must include Windows Scoop install command"
  );
});

test("Quick Undo hotkey is documented consistently across READMEs and landing FAQs", () => {
  const readmeEn = fs.readFileSync(path.join(REPO_ROOT, "README.md"), "utf8");
  assert.ok(
    readmeEn.includes("Quick Undo") &&
      readmeEn.includes("Right Option") &&
      readmeEn.includes("Right Alt") &&
      readmeEn.includes("undo_hotkey"),
    "README.md must surface Quick Undo with Right Option / Right Alt and undo_hotkey"
  );

  const readmeRu = fs.readFileSync(path.join(REPO_ROOT, "README.ru.md"), "utf8");
  assert.ok(
    readmeRu.includes("Quick Undo") &&
      readmeRu.includes("правого Option") &&
      readmeRu.includes("правого Alt") &&
      readmeRu.includes("undo_hotkey"),
    "README.ru.md must surface Quick Undo with Right Option / Right Alt and undo_hotkey"
  );

  for (const relPath of [
    "site/index.html",
    "site/he/index.html",
    "site/ru/index.html",
    "site/linux/index.html",
    "site/alternatives/index.html",
    "site/he/alternatives/index.html",
    "site/ru/alternatives/index.html",
  ]) {
    const html = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    assert.ok(
      html.includes("Right Alt") && html.includes("undo_hotkey"),
      `${relPath} must document Quick Undo hotkey (Right Alt / undo_hotkey)`
    );
  }
});

test("alternatives pages reflect native Linux Wayland compositors (GNOME, KDE Plasma, Sway, Hyprland) and valid JSON-LD", () => {
  for (const relPath of [
    "site/alternatives/index.html",
    "site/he/alternatives/index.html",
    "site/ru/alternatives/index.html",
  ]) {
    const html = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    for (const compositor of ["GNOME", "KDE Plasma", "Sway", "Hyprland"]) {
      assert.ok(
        html.includes(compositor),
        `${relPath}: must document native Linux Wayland support for ${compositor}`
      );
    }
    assert.ok(
      !html.includes("GNOME Wayland"),
      `${relPath}: must not contain stale GNOME-only 'GNOME Wayland' copy`
    );
    const ldBlocks = [...html.matchAll(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/g)];
    assert.ok(ldBlocks.length >= 2, `${relPath}: expected at least 2 JSON-LD blocks`);
    for (const match of ldBlocks) {
      assert.doesNotThrow(() => JSON.parse(match[1]), `${relPath}: invalid JSON-LD block`);
    }
  }
});

test("GitHub repo links on site/ preserve Referer (rel=noopener) while third-party links keep noreferrer", () => {
  const pages = [
    "site/index.html",
    "site/he/index.html",
    "site/ru/index.html",
    "site/linux/index.html",
    "site/alternatives/index.html",
    "site/he/alternatives/index.html",
    "site/ru/alternatives/index.html",
    "site/fix/index.html",
    "site/he/fix/index.html",
    "site/ru/fix/index.html",
  ];
  let repoLinksChecked = 0;
  let sponsorLinksChecked = 0;

  for (const relPath of pages) {
    const html = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    const anchors = [...html.matchAll(/<a\b[^>]*>/g)];
    for (const [tag] of anchors) {
      const hrefMatch = tag.match(/href="([^"]+)"/);
      if (!hrefMatch) continue;
      const href = hrefMatch[1];
      if (href.startsWith("https://github.com/uriva/retype") && /target="_blank"/.test(tag)) {
        repoLinksChecked += 1;
        assert.ok(
          /rel="noopener"/.test(tag) && !/noreferrer/i.test(tag),
          `${relPath}: GitHub repo link must use rel="noopener" without noreferrer: ${tag}`
        );
      } else if (/^https:\/\/(heyintro\.me|prompt2bot\.com|supergreen\.cc)\b/.test(href)) {
        sponsorLinksChecked += 1;
        assert.ok(
          /rel="noopener noreferrer"/.test(tag),
          `${relPath}: third-party link must preserve rel="noopener noreferrer": ${tag}`
        );
      }
    }
    assert.ok(
      !html.includes('.rel = "noopener noreferrer"'),
      `${relPath}: JS GitHub release fallback links must use rel = "noopener"`
    );
  }

  assert.ok(repoLinksChecked >= 79, `expected >= 79 GitHub repo links checked, got ${repoLinksChecked}`);
  assert.equal(sponsorLinksChecked, 9, `expected 9 third-party sponsor links checked, got ${sponsorLinksChecked}`);
});

test("macOS Secure Event Input defense-in-depth note is synced across READMEs and EN/HE/RU site pages", () => {
  for (const relPath of [
    "README.md",
    "README.he.md",
    "README.ru.md",
    "SECURITY.md",
    "site/index.html",
    "site/he/index.html",
    "site/ru/index.html",
    "site/alternatives/index.html",
    "site/he/alternatives/index.html",
    "site/ru/alternatives/index.html",
  ]) {
    const content = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    assert.ok(
      content.includes("Secure Event Input") && content.includes("IsSecureEventInputEnabled()"),
      `${relPath}: must document macOS Secure Event Input / IsSecureEventInputEnabled()`
    );
  }
});

test("fixWrongLayoutText handles all 5 modes, auto-detection, punctuation, and window export", () => {
  assert.equal(typeof engine.fixWrongLayoutText, "function");

  // Also verify browser window.RetypeDemoEngine export
  const browserSandbox = { window: {} };
  browserSandbox.globalThis = browserSandbox;
  const engineSrc = fs.readFileSync(path.join(REPO_ROOT, "site/demo-engine.js"), "utf8");
  vm.runInNewContext(engineSrc, browserSandbox);
  assert.equal(
    typeof browserSandbox.window.RetypeDemoEngine?.fixWrongLayoutText,
    "function",
    "window.RetypeDemoEngine must export fixWrongLayoutText"
  );

  // Auto mode: EN->HE regardless of preferredLang
  for (const preferredLang of ["he", "ru", "en"]) {
    const heRes = engine.fixWrongLayoutText("akuo guko, nv akunl?", { mode: "auto", preferredLang });
    assert.equal(heRes.output, "שלום עולם, מה שלומך?");
    assert.equal(heRes.detectedDirection, "en-to-he");
    assert.equal(heRes.changedTokens, 4);
    assert.equal(heRes.mode, "auto");
  }

  // Auto mode: EN->RU regardless of preferredLang
  for (const preferredLang of ["he", "ru", "en"]) {
    const ruRes = engine.fixWrongLayoutText("ghbdtn vbh, rfr ltkf?", { mode: "auto", preferredLang });
    assert.equal(ruRes.output, "привет мир, как дела?");
    assert.equal(ruRes.detectedDirection, "en-to-ru");
    assert.equal(ruRes.changedTokens, 4);
    assert.equal(ruRes.mode, "auto");
  }

  // Auto mode: HE->EN with geresh, apostrophe, and punctuation
  const heToEn1 = engine.fixWrongLayoutText("יקךךם ׳םרךג", { mode: "auto" });
  assert.equal(heToEn1.output, "hello world");
  assert.equal(heToEn1.detectedDirection, "he-to-en");
  assert.equal(heToEn1.changedTokens, 2);

  const heToEn2 = engine.fixWrongLayoutText("יקךךם, ים׳ שרק טםו?", { mode: "auto" });
  assert.equal(heToEn2.output, "hello, how are you?");
  assert.equal(heToEn2.detectedDirection, "he-to-en");
  assert.equal(heToEn2.changedTokens, 4);

  const heToEn3 = engine.fixWrongLayoutText("איק ׳קשאיקר ןד ךםהקךט", { mode: "auto" });
  assert.equal(heToEn3.output, "the weather is lovely");
  assert.equal(heToEn3.detectedDirection, "he-to-en");

  // Auto mode: RU->EN including uppercase preservation & contractions
  const ruToEn1 = engine.fixWrongLayoutText("руддщ цщкдв", { mode: "auto" });
  assert.equal(ruToEn1.output, "hello world");
  assert.equal(ruToEn1.detectedDirection, "ru-to-en");
  assert.equal(ruToEn1.changedTokens, 2);

  const ruToEn2 = engine.fixWrongLayoutText("ершы шы ф еуые", { mode: "auto" });
  assert.equal(ruToEn2.output, "this is a test");
  assert.equal(ruToEn2.detectedDirection, "ru-to-en");
  assert.equal(ruToEn2.changedTokens, 4);

  const ruToEn3 = engine.fixWrongLayoutText("Руддщ, цщкдв! вщтэе цщккн.", { mode: "auto" });
  assert.equal(ruToEn3.output, "Hello, world! don't worry.");
  assert.equal(ruToEn3.detectedDirection, "ru-to-en");

  // Explicit modes deterministically convert
  assert.equal(engine.fixWrongLayoutText("hello world", { mode: "en-to-he" }).output, "יקךךם 'םרךג");
  assert.equal(engine.fixWrongLayoutText("שלום עולם", { mode: "he-to-en" }).output, "akuo guko");
  assert.equal(engine.fixWrongLayoutText("hello world", { mode: "en-to-ru" }).output, "руддщ цщкдв");
  assert.equal(engine.fixWrongLayoutText("привет мир", { mode: "ru-to-en" }).output, "ghbdtn vbh");
});

test("fixWrongLayoutText preserves multi-line whitespace, URLs, emails, handles, numbers, code, and leaves clean text untouched", () => {
  // Already clean text in EN, HE, RU stays completely untouched
  for (const clean of [
    "",
    "   \n\t  ",
    "Hello world, how are you?",
    "שלום עולם, מה שלומך?",
    "Привет мир, как дела?",
    "[foo] {bar} const user_id = 42;",
  ]) {
    const res = engine.fixWrongLayoutText(clean, { mode: "auto" });
    assert.equal(res.output, clean, `Clean input must not change: ${JSON.stringify(clean)}`);
    assert.equal(res.detectedDirection, "none");
    assert.equal(res.changedTokens, 0);
  }

  // Multi-line Hebrew gibberish preserving exact indentation, blank lines, URLs, emails, handles, hashtags, numbers, and code
  const multiHe = [
    "akuo guko!",
    "",
    "  ,usv rcv https://retype.uriv.me www.example.com",
    "\ttest@example.com @uriva #retype 42 3.14",
    "    foo_bar camelCase foo/bar file.rs",
  ].join("\n");
  const multiHeExpected = [
    "שלום עולם!",
    "",
    "  תודה רבה https://retype.uriv.me www.example.com",
    "\ttest@example.com @uriva #retype 42 3.14",
    "    foo_bar camelCase foo/bar file.rs",
  ].join("\n");
  const resHe = engine.fixWrongLayoutText(multiHe, { mode: "auto" });
  assert.equal(resHe.output, multiHeExpected);
  assert.equal(resHe.detectedDirection, "en-to-he");
  assert.equal(resHe.changedTokens, 4);

  // Multi-line Russian gibberish with protected tokens & quotes/parens
  const multiRu = "Ghbdtn, (vbh)!\n  [jhjij cgfcb,j/ https://retype.uriv.me user@example.com @dev #ru 2026 foo_bar myFunc src/main.rs";
  const multiRuExpected = "Привет, (мир)!\n  хорошо спасибо. https://retype.uriv.me user@example.com @dev #ru 2026 foo_bar myFunc src/main.rs";
  const resRu = engine.fixWrongLayoutText(multiRu, { mode: "auto" });
  assert.equal(resRu.output, multiRuExpected);
  assert.equal(resRu.detectedDirection, "en-to-ru");
  assert.equal(resRu.changedTokens, 4);
});

test("EN_TO_HE and HE_TO_EN bracket symmetry ([ <-> ]) matches Israeli SI-1452 and src/keycodes.rs", () => {
  assert.equal(engine.EN_TO_HE["["], "]");
  assert.equal(engine.EN_TO_HE["]"], "[");
  assert.equal(engine.HE_TO_EN["]"], "[");
  assert.equal(engine.HE_TO_EN["["], "]");

  assert.equal(engine.mapEnToHe("[]"), "][");
  assert.equal(engine.mapHeToEn("]["), "[]");
  assert.equal(engine.mapHeToEn(engine.mapEnToHe("a[b]c")), "a[b]c");
  assert.equal(engine.mapEnToHe(engine.mapHeToEn("ש]נ[ב")), "ש]נ[ב");

  // Internal bracket round-trip and inverted outer brackets typed on Hebrew layout
  assert.equal(engine.fixWrongLayoutText("akuo[guko", { mode: "en-to-he" }).output, "שלום]עולם");
  assert.equal(engine.fixWrongLayoutText("שלום]עולם", { mode: "he-to-en" }).output, "akuo[guko");
  assert.equal(engine.fixWrongLayoutText("]יקךךם ׳םרךג[", { mode: "he-to-en" }).output, "[hello world]");
  assert.equal(engine.fixWrongLayoutText("]יקךךם ׳םרךג[", { mode: "auto" }).output, "[hello world]");
  assert.equal(engine.fixWrongLayoutText("[akuo guko]", { mode: "auto" }).output, "[שלום עולם]");
});

test("fixWrongLayoutText auto mode converts mixed-language / partial wrong-layout text cleanly", () => {
  const mixedCases = [
    ["I typed akuo guko today", "I typed שלום עולם today", "en-to-he", 2],
    ["sorry ghbdtn vbh", "sorry привет мир", "en-to-ru", 2],
    ["תראה את ה יקךךם", "תראה את ה hello", "he-to-en", 1],
    ["תראה את ה יקךךם world", "תראה את ה hello world", "he-to-en", 1],
    ["hello akuo guko", "hello שלום עולם", "en-to-he", 2],
    ["React akuo guko", "React שלום עולם", "en-to-he", 2],
    ["שלום יקךךם ׳םרךג", "שלום hello world", "he-to-en", 2],
    ["привет руддщ цщкдв", "привет hello world", "ru-to-en", 2],
    ["שלום, יקךךם ים׳ שרק טםו?", "שלום, hello how are you?", "he-to-en", 4],
    ["sorry ghbdtn b gjrf", "sorry привет и пока", "en-to-ru", 3],
    ["Hello world!\nakuo guko", "Hello world!\nשלום עולם", "en-to-he", 2],
    ["I said akuo guko and then ghbdtn vbh", "I said שלום עולם and then привет мир", "mixed", 4],
    ["send to user@example.com akuo guko", "send to user@example.com שלום עולם", "en-to-he", 2],
    ["akuo", "שלום", "en-to-he", 1],
    ["ghbdtn", "привет", "en-to-ru", 1],
    ["יקךךם", "hello", "he-to-en", 1],
    ["руддщ", "hello", "ru-to-en", 1],
  ];

  for (const [input, expectedOutput, expectedDir, expectedChanged] of mixedCases) {
    const res = engine.fixWrongLayoutText(input, { mode: "auto" });
    assert.equal(res.output, expectedOutput, `Mixed input: ${JSON.stringify(input)}`);
    assert.equal(res.detectedDirection, expectedDir, `Direction for: ${JSON.stringify(input)}`);
    assert.equal(res.changedTokens, expectedChanged, `Changed count for: ${JSON.stringify(input)}`);
    assert.equal(res.mode, "auto");
  }
});

test("fixWrongLayoutText auto mode keeps normal EN/HE/RU, bilingual text, code, URLs, emails, and ambiguous slang 100% untouched", () => {
  const zeroFpCases = [
    "Hello world, how are you doing today?",
    "I heard a loud bang today",
    "my neck hurts after coding",
    "they carry guns in the movie",
    "React vs Vue",
    "Docker vs Podman",
    "I think tbh it works great",
    "tbh",
    "vs",
    "bang",
    "guns",
    "neck",
    "שלום, מה קורה היום בתל אביב?",
    "אני אוהב בשר כשר",
    "בשר",
    "Привет, завтра встреча в офисе в 10:00",
    "привет ща приду",
    "ща",
    "I live in תל אביב",
    "Привет, how are you?",
    "Привет world",
    "const foo = bar[0];",
    "let x = arr[i] + obj.prop;",
    "API HTTP JSON SQL CSS HTML CLI",
    "check https://retype.uriv.me or email test@example.com",
  ];

  for (const sample of zeroFpCases) {
    const res = engine.fixWrongLayoutText(sample, { mode: "auto" });
    assert.equal(res.output, sample, `Unexpected change for: ${JSON.stringify(sample)}`);
    assert.equal(res.detectedDirection, "none", `Expected none direction for: ${JSON.stringify(sample)}`);
    assert.equal(res.changedTokens, 0, `Expected 0 changes for: ${JSON.stringify(sample)}`);
  }
});

test("online layout fixer pages (/fix/, /he/fix/, /ru/fix/) have valid HTML, SEO, JSON-LD, and live interactive wiring", () => {
  const fixPages = [
    {
      relPath: "site/fix/index.html",
      canonical: "https://retype.uriv.me/fix/",
      ogImage: "https://retype.uriv.me/og.png?v=6",
      ogLocale: "en_US",
      htmlOpen: '<html lang="en">',
      downloadHref: 'href="/#download"',
      sampleInput: "akuo guko, nv akunl?",
      sampleOutput: "שלום עולם, מה שלומך?",
      expectedDir: "rtl",
      sampleInputLtr: "יקךךם ׳םרךג",
      sampleOutputLtr: "hello world",
      copiedLabel: "Copied!",
      mixedLabel: "Mixed layouts",
    },
    {
      relPath: "site/he/fix/index.html",
      canonical: "https://retype.uriv.me/he/fix/",
      ogImage: "https://retype.uriv.me/og.png?v=6",
      ogLocale: "he_IL",
      htmlOpen: '<html lang="he" dir="rtl">',
      downloadHref: 'href="/he/#download"',
      sampleInput: "akuo guko, nv akunl?",
      sampleOutput: "שלום עולם, מה שלומך?",
      expectedDir: "rtl",
      sampleInputLtr: "יקךךם ׳םרךג",
      sampleOutputLtr: "hello world",
      copiedLabel: "הועתק!",
      mixedLabel: "שפות מעורבות",
    },
    {
      relPath: "site/ru/fix/index.html",
      canonical: "https://retype.uriv.me/ru/fix/",
      ogImage: "https://retype.uriv.me/og-ru.png?v=1",
      ogLocale: "ru_RU",
      htmlOpen: '<html lang="ru">',
      downloadHref: 'href="/ru/#download"',
      sampleInput: "ghbdtn vbh, rfr ltkf?",
      sampleOutput: "привет мир, как дела?",
      expectedDir: "ltr",
      sampleInputLtr: "руддщ цщкдв",
      sampleOutputLtr: "hello world",
      copiedLabel: "Скопировано!",
      mixedLabel: "Смешанные раскладки",
    },
  ];

  for (const spec of fixPages) {
    const html = fs.readFileSync(path.join(REPO_ROOT, spec.relPath), "utf8");
    assert.ok(html.includes(spec.htmlOpen), `${spec.relPath}: missing ${spec.htmlOpen}`);
    assert.ok(html.includes(`<link rel="canonical" href="${spec.canonical}" />`), `${spec.relPath}: missing canonical`);
    assert.ok(html.includes(`<meta property="og:url" content="${spec.canonical}" />`), `${spec.relPath}: missing og:url`);
    assert.ok(html.includes(`<meta property="og:locale" content="${spec.ogLocale}" />`), `${spec.relPath}: missing og:locale`);
    assert.ok(html.includes(`<meta property="og:image" content="${spec.ogImage}" />`), `${spec.relPath}: missing og:image`);
    assert.ok(html.includes(`<meta name="twitter:image" content="${spec.ogImage}" />`), `${spec.relPath}: missing twitter:image`);
    assert.ok(html.includes(spec.downloadHref), `${spec.relPath}: missing localized download CTA ${spec.downloadHref}`);
    assert.ok(html.includes("brew tap uriva/retype https://github.com/uriva/retype"), `${spec.relPath}: missing Homebrew snippet`);
    assert.ok(html.includes("winget install UriValevski.Retype"), `${spec.relPath}: missing WinGet snippet`);
    assert.ok(html.includes("curl -fsSL https://retype.uriv.me/install.sh | sh"), `${spec.relPath}: missing Linux curl quick-install snippet`);
    assert.ok(html.includes(".deb") && html.includes(".rpm") && html.includes('href="/linux/"'), `${spec.relPath}: missing Linux .deb/.rpm package note linking /linux/`);

    for (const [lang, href] of [
      ["en", "https://retype.uriv.me/fix/"],
      ["he", "https://retype.uriv.me/he/fix/"],
      ["ru", "https://retype.uriv.me/ru/fix/"],
      ["x-default", "https://retype.uriv.me/fix/"],
    ]) {
      assert.ok(
        html.includes(`<link rel="alternate" hreflang="${lang}" href="${href}" />`),
        `${spec.relPath}: missing hreflang=${lang}`
      );
    }

    // Script placement & syntax
    const headMatch = html.match(/<head>([\s\S]*?)<\/head>/i);
    const bodyMatch = html.match(/<body>([\s\S]*?)<\/body>/i);
    assert.ok(headMatch && bodyMatch, `${spec.relPath}: missing head/body`);
    assert.equal((headMatch[1].match(/demo-engine\.js/g) || []).length, 0);
    assert.equal((bodyMatch[1].match(/<script\s+src="\/demo-engine\.js"><\/script>/g) || []).length, 1);

    // JSON-LD WebApplication + FAQPage
    const jsonLdMatches = [...html.matchAll(/<script\s+type="application\/ld\+json">([\s\S]*?)<\/script>/g)];
    assert.equal(jsonLdMatches.length, 2, `${spec.relPath}: expected WebApplication + FAQPage JSON-LD`);
    const schemas = jsonLdMatches.map((m) => JSON.parse(m[1]));
    assert.ok(schemas.some((s) => s["@type"] === "WebApplication"), `${spec.relPath}: missing WebApplication schema`);
    const faqSchema = schemas.find((s) => s["@type"] === "FAQPage");
    assert.ok(faqSchema && faqSchema.mainEntity.length >= 5, `${spec.relPath}: expected >= 5 FAQ entries`);

    // Balanced HTML tags
    for (const tag of ["html", "head", "body", "header", "main", "section", "details", "summary", "footer", "textarea", "script", "style"]) {
      const opens = (html.match(new RegExp(`<${tag}(?:\\s|>)`, "gi")) || []).length;
      const closes = (html.match(new RegExp(`</${tag}>`, "gi")) || []).length;
      assert.equal(opens, closes, `${spec.relPath}: unbalanced <${tag}> tags`);
    }

    // Inline script syntax & live DOM interaction in VM
    const inlineScripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    assert.equal(inlineScripts.length, 2, `${spec.relPath}: expected theme script + tool script`);
    inlineScripts.forEach((m, idx) => {
      assert.doesNotThrow(() => new vm.Script(m[1], { filename: `${spec.relPath}#${idx}` }));
    });

    const byId = new Map();
    function makeEl(id = "") {
      const listeners = {};
      return {
        id,
        value: "",
        disabled: id === "copy-output-btn",
        textContent: "",
        dataset: {},
        attrs: {},
        style: {},
        listeners,
        classList: {
          classes: new Set(),
          add(c) { this.classes.add(c); },
          remove(c) { this.classes.delete(c); },
          toggle(c, force) {
            if (force === undefined) {
              if (this.classes.has(c)) this.classes.delete(c);
              else this.classes.add(c);
            } else if (force) this.classes.add(c);
            else this.classes.delete(c);
          },
          contains(c) { return this.classes.has(c); },
        },
        setAttribute(k, v) { this.attrs[k] = String(v); },
        addEventListener(ev, fn) { (listeners[ev] ||= []).push(fn); },
        emit(ev) { (listeners[ev] || []).forEach((fn) => fn({ target: this })); },
        focus() { this.focused = true; },
      };
    }
    const getEl = (id) => {
      if (!byId.has(id)) byId.set(id, makeEl(id));
      return byId.get(id);
    };
    const modeBtns = ["auto", "en-to-he", "he-to-en", "en-to-ru", "ru-to-en"].map((m) => {
      const b = makeEl();
      b.dataset.mode = m;
      return b;
    });
    const exampleChip = makeEl();
    exampleChip.dataset.sample = spec.sampleInput;
    const copied = [];

    const sandbox = {
      console,
      setTimeout: () => 0,
      clearTimeout: () => {},
      localStorage: { getItem: () => null, setItem() {} },
      navigator: {
        clipboard: {
          writeText: (txt) => {
            copied.push(txt);
            return { then(ok) { ok(); } };
          },
        },
      },
      window: {
        RetypeDemoEngine: engine,
      },
      document: {
        documentElement: makeEl("html"),
        getElementById: getEl,
        querySelector: () => makeEl(),
        querySelectorAll: (sel) => {
          if (sel === ".mode-btn") return modeBtns;
          if (sel === ".example-chip") return [exampleChip];
          return [];
        },
      },
    };

    vm.runInNewContext(inlineScripts[1][1], sandbox);
    const inputEl = getEl("fix-input");
    const outputEl = getEl("fix-output");
    const statusEl = getEl("status-badge");
    const copyBtn = getEl("copy-output-btn");
    const copyLabel = getEl("copy-output-label");
    const clearBtn = getEl("clear-btn");

    // Clicking example chip populates and converts live
    exampleChip.emit("click");
    assert.equal(outputEl.value, spec.sampleOutput, `${spec.relPath}: example chip conversion mismatch`);
    assert.equal(outputEl.attrs.dir, spec.expectedDir, `${spec.relPath}: output dir mismatch`);
    assert.equal(copyBtn.disabled, false);

    // Copy fixed text button copies and shows localized feedback
    copyBtn.emit("click");
    assert.deepEqual(copied, [spec.sampleOutput]);
    assert.equal(copyLabel.textContent, spec.copiedLabel);

    // Typing English-in-HE/RU flips output dir to ltr
    inputEl.value = spec.sampleInputLtr;
    inputEl.emit("input");
    assert.equal(outputEl.value, spec.sampleOutputLtr);
    assert.equal(outputEl.attrs.dir, "ltr");

    // Mixed multi-direction text renders localized mixed-layout status badge without raw undefined
    inputEl.value = "I said akuo guko and then ghbdtn vbh";
    inputEl.emit("input");
    assert.equal(outputEl.value, "I said שלום עולם and then привет мир");
    assert.ok(
      statusEl.textContent.includes(spec.mixedLabel) && !statusEl.textContent.includes("undefined"),
      `${spec.relPath}: unexpected mixed status badge "${statusEl.textContent}"`
    );
    assert.ok(statusEl.classList.contains("active-fix"), `${spec.relPath}: mixed status badge should have active-fix`);

    // Clear button resets input & output
    clearBtn.emit("click");
    assert.equal(inputEl.value, "");
    assert.equal(outputEl.value, "");
    assert.equal(copyBtn.disabled, true);
  }
});

test("all 7 existing site pages link to the localized /fix/ online layout fixer tool", () => {
  const expectedLinks = [
    ["site/index.html", 'href="/fix/"'],
    ["site/he/index.html", 'href="/he/fix/"'],
    ["site/ru/index.html", 'href="/ru/fix/"'],
    ["site/alternatives/index.html", 'href="/fix/"'],
    ["site/he/alternatives/index.html", 'href="/he/fix/"'],
    ["site/ru/alternatives/index.html", 'href="/ru/fix/"'],
    ["site/linux/index.html", 'href="/fix/"'],
  ];
  for (const [relPath, href] of expectedLinks) {
    const html = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    assert.ok(html.includes(href), `${relPath}: missing link ${href}`);
  }
});

test("README.he.md exists with full v0.3.34 parity and all 3 READMEs have 3-way language links on line 3", () => {
  const enLines = fs.readFileSync(path.join(REPO_ROOT, "README.md"), "utf8").split("\n");
  const heText = fs.readFileSync(path.join(REPO_ROOT, "README.he.md"), "utf8");
  const heLines = heText.split("\n");
  const ruLines = fs.readFileSync(path.join(REPO_ROOT, "README.ru.md"), "utf8").split("\n");

  assert.equal(enLines[2], "**English** | [עברית](README.he.md) | [Русский](README.ru.md)");
  assert.equal(heLines[2], "[English](README.md) | **עברית** | [Русский](README.ru.md)");
  assert.equal(ruLines[2], "[English](README.md) | [עברית](README.he.md) | **Русский**");

  for (const required of [
    "https://retype.uriv.me/he/",
    "https://retype.uriv.me/he/fix/",
    "brew tap uriva/retype https://github.com/uriva/retype && brew install --cask retype",
    "winget install UriValevski.Retype",
    "winget upgrade UriValevski.Retype",
    "winget uninstall UriValevski.Retype",
    "scoop bucket add retype https://github.com/uriva/retype; scoop install retype",
    "curl -fsSL https://retype.uriv.me/install.sh",
    "xattr -cr /Applications/Retype.app",
    "Open Anyway",
    "Allow Anyway",
    "⇄ !",
    "Accessibility",
    "Secure Event Input",
    "IsSecureEventInputEnabled()",
    "Quick Undo",
    "Right Option",
    "Right Alt",
    "undo_hotkey",
    "/Applications/Retype.app/Contents/MacOS/Retype test",
    "(docs/demo.gif)",
  ]) {
    assert.ok(heText.includes(required), `README.he.md missing "${required}"`);
  }
});

test("all 3 READMEs link localized /fix/ tools and document Linux .rpm packages", () => {
  const specs = [
    ["README.md", "https://retype.uriv.me/fix/", "sudo dnf install"],
    ["README.he.md", "https://retype.uriv.me/he/fix/", "sudo dnf install"],
    ["README.ru.md", "https://retype.uriv.me/ru/fix/", "sudo dnf install"],
  ];
  for (const [relPath, fixUrl, dnfCmd] of specs) {
    const content = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    assert.ok(content.includes(fixUrl), `${relPath}: missing localized online layout fixer link ${fixUrl}`);
    assert.ok(content.includes(".rpm") && content.includes(dnfCmd), `${relPath}: missing Linux .rpm install documentation`);
  }
});

test("Nix flake install instructions and docs/nix.md links stay in sync across READMEs and all site pages", async () => {
  const nixRunCmd = "nix run github:uriva/retype -- run";
  const nixProfileCmd = "nix profile install github:uriva/retype";
  const nixDocsUrl = "https://github.com/uriva/retype/blob/main/docs/nix.md";

  for (const [relPath, requireProfile] of [
    ["README.md", false],
    ["README.he.md", true],
    ["README.ru.md", true],
  ]) {
    const content = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    assert.ok(content.includes(nixRunCmd), `${relPath}: missing Nix flake command "${nixRunCmd}"`);
    assert.ok(content.includes("nix develop"), `${relPath}: missing nix develop note`);
    assert.ok(content.includes("(docs/nix.md)"), `${relPath}: missing link to docs/nix.md`);
    assert.ok(content.includes("NixOS") && content.includes("nix-darwin"), `${relPath}: missing NixOS / nix-darwin mention`);
    if (requireProfile) {
      assert.ok(content.includes(nixProfileCmd), `${relPath}: missing "${nixProfileCmd}"`);
    }
  }

  for (const relPath of ["site/fix/index.html", "site/he/fix/index.html", "site/ru/fix/index.html"]) {
    const html = fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8");
    assert.ok(html.includes(nixRunCmd), `${relPath}: missing Nix flake command in quick-install meta`);
    assert.ok(
      html.includes(`href="${nixDocsUrl}" target="_blank" rel="noopener"`),
      `${relPath}: missing docs/nix.md link with rel="noopener"`
    );
  }

  const downloadPages = [
    { relPath: "site/index.html", curlLabel: "Install via install.sh", nixLabel: "Run via Nix flake", hasTabs: true },
    { relPath: "site/he/index.html", curlLabel: "התקנה דרך install.sh", nixLabel: "הפעלה דרך Nix flake", hasTabs: true },
    { relPath: "site/ru/index.html", curlLabel: "Установка через install.sh", nixLabel: "Запуск через Nix flake", hasTabs: true },
    { relPath: "site/linux/index.html", curlLabel: "Install via install.sh", nixLabel: "Run via Nix flake", hasTabs: false },
    { relPath: "site/alternatives/index.html", curlLabel: "Install via install.sh", nixLabel: "Run via Nix flake", hasTabs: true },
    { relPath: "site/he/alternatives/index.html", curlLabel: "התקנה דרך install.sh", nixLabel: "הפעלה דרך Nix flake", hasTabs: true },
    { relPath: "site/ru/alternatives/index.html", curlLabel: "Установка через install.sh", nixLabel: "Запуск через Nix flake", hasTabs: true },
  ];

  for (const spec of downloadPages) {
    const html = fs.readFileSync(path.join(REPO_ROOT, spec.relPath), "utf8");
    assert.ok(
      html.includes(`href="${nixDocsUrl}" target="_blank" rel="noopener"`),
      `${spec.relPath}: missing docs/nix.md link with rel="noopener"`
    );

    const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    const mainScript = scripts[scripts.length - 1][1];
    const byId = new Map();
    function makeEl(tag = "div") {
      const listeners = {};
      return {
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        href: "",
        title: "",
        value: "",
        textContent: "",
        _innerHTML: "",
        get innerHTML() {
          return this._innerHTML;
        },
        set innerHTML(v) {
          this._innerHTML = String(v);
          if (v === "") this.children = [];
        },
        hidden: false,
        dataset: {},
        style: {},
        children: [],
        attrs: {},
        listeners,
        classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
        setAttribute(k, v) {
          this.attrs[k] = String(v);
        },
        removeAttribute(k) {
          delete this.attrs[k];
        },
        addEventListener(ev, fn) {
          (listeners[ev] ||= []).push(fn);
        },
        click() {
          (listeners.click || []).forEach((fn) => fn({ target: this }));
        },
        appendChild(child) {
          this.children.push(child);
          return child;
        },
        querySelector(sel) {
          if (sel === ".dl-btn-title") return (this._titleEl ||= makeEl("span"));
          if (sel === ".dl-btn-sub") return (this._subEl ||= makeEl("span"));
          return null;
        },
        getBoundingClientRect: () => ({ top: 0, bottom: 100 }),
      };
    }
    const osTabs = ["mac", "windows", "linux"].map((os) => {
      const tab = makeEl("button");
      tab.dataset.os = os;
      return tab;
    });
    const getEl = (id) => {
      if (!byId.has(id)) {
        const el = makeEl("div");
        el.id = id;
        byId.set(id, el);
      }
      return byId.get(id);
    };
    const copied = [];
    const sandbox = {
      console,
      URL,
      URLSearchParams,
      setTimeout: () => 0,
      clearTimeout: () => {},
      Promise,
      Date,
      Math,
      JSON,
      localStorage: { getItem: () => null, setItem() {} },
      sessionStorage: { getItem: () => null, setItem() {} },
      navigator: {
        userAgent: "Mozilla/5.0 (X11; Linux x86_64)",
        languages: ["en-US"],
        clipboard: {
          writeText: async (txt) => {
            copied.push(txt);
          },
        },
      },
      window: {
        location: { search: "" },
        innerHeight: 900,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        RetypeDemoEngine: engine,
      },
      document: {
        documentElement: makeEl("html"),
        getElementById: getEl,
        querySelector: () => makeEl("meta"),
        querySelectorAll: (sel) => (sel === ".os-tab" ? osTabs : []),
        addEventListener() {},
        createElement: (tag) => makeEl(tag),
      },
      fetch: async () => ({ ok: false }),
    };

    vm.runInNewContext(mainScript, sandbox);
    if (spec.hasTabs) {
      osTabs[2].click();
    }
    const dlContainer = byId.get("download-buttons");
    const boxes = dlContainer.children.filter((c) => c.className === "quick-cmd-box");
    assert.equal(boxes.length, 2, `${spec.relPath}: expected install.sh + Nix flake quick-cmd-box elements on Linux`);
    const [curlBox, nixBox] = boxes;
    assert.equal(
      curlBox.children.find((c) => c.className.includes("quick-cmd-code"))?.textContent,
      "curl -fsSL https://retype.uriv.me/install.sh | sh",
      `${spec.relPath}: unexpected Linux install.sh command`
    );
    assert.equal(curlBox.attrs["aria-label"], spec.curlLabel, `${spec.relPath}: unexpected install.sh aria-label`);
    assert.equal(
      nixBox.children.find((c) => c.className.includes("quick-cmd-code"))?.textContent,
      nixRunCmd,
      `${spec.relPath}: unexpected Nix flake command`
    );
    assert.equal(nixBox.attrs["aria-label"], spec.nixLabel, `${spec.relPath}: unexpected Nix flake aria-label`);
    nixBox.children.find((c) => c.className === "quick-copy-btn")?.click();
    assert.deepEqual(copied, [nixRunCmd], `${spec.relPath}: clicking Nix copy button must copy "${nixRunCmd}"`);
    if (spec.hasTabs) {
      const firstOpen = byId.get("first-open-note");
      assert.ok(
        firstOpen.innerHTML.includes(nixDocsUrl),
        `${spec.relPath}: Linux #first-open-note must link to ${nixDocsUrl}`
      );
    }
  }
});

test("IndexNow static key file and non-blocking deploy.yml ping stay in sync", () => {
  const key = "8f4c2a9e7b1d4056a3e9c82f1b6d4e70";
  assert.match(key, /^[0-9a-f]{32}$/);
  const keyPath = path.join(REPO_ROOT, "site", `${key}.txt`);
  assert.ok(fs.existsSync(keyPath), `missing IndexNow key file site/${key}.txt`);
  const keyBody = fs.readFileSync(keyPath, "utf8").trim();
  assert.equal(keyBody, key, `site/${key}.txt must contain exact key`);

  const deployYml = fs.readFileSync(path.join(REPO_ROOT, ".github/workflows/deploy.yml"), "utf8");
  assert.ok(deployYml.includes("continue-on-error: true"), "deploy.yml: IndexNow step must be non-blocking");
  assert.ok(deployYml.includes(key), "deploy.yml: IndexNow step must reference the exact static key");
  assert.ok(deployYml.includes("https://api.indexnow.org/indexnow"), "deploy.yml: missing api.indexnow.org endpoint");
  assert.ok(deployYml.includes("https://yandex.com/indexnow"), "deploy.yml: missing yandex.com/indexnow endpoint");
});
