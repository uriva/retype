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
  ];

  for (const sample of safeInputs) {
    const { value, events } = typeSequence(sample);
    assert.equal(value, sample, `Unexpected change for ${JSON.stringify(sample)}`);
    assert.equal(events.length, 0, `Unexpected events for ${JSON.stringify(sample)}`);
  }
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

  // 2. All JSON-LD scripts parse cleanly
  const jsonLdMatches = [...html.matchAll(/<script\s+type="application\/ld\+json">([\s\S]*?)<\/script>/g)];
  assert.ok(jsonLdMatches.length >= 2, `${relPath}: expected SoftwareApplication + FAQPage JSON-LD`);
  const jsonLds = jsonLdMatches.map((m, idx) => {
    try {
      return JSON.parse(m[1]);
    } catch (err) {
      assert.fail(`${relPath}: invalid JSON-LD #${idx + 1}: ${err.message}`);
    }
  });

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
  for (const tag of ["html", "head", "body", "header", "main", "section", "details", "summary", "footer", "script", "style"]) {
    const opens = (html.match(new RegExp(`<${tag}(?:\\s|>)`, "gi")) || []).length;
    const closes = (html.match(new RegExp(`</${tag}>`, "gi")) || []).length;
    assert.equal(opens, closes, `${relPath}: unbalanced <${tag}> tags (${opens} open vs ${closes} close)`);
  }

  // 5. Required OG & Twitter metadata preserved
  for (const prop of ['property="og:title"', 'property="og:description"', 'property="og:image"', 'property="og:url"', 'name="twitter:card"', 'name="twitter:image"']) {
    assert.ok(html.includes(prop), `${relPath}: missing ${prop}`);
  }

  // 6. Hero secondary CTA is Star on GitHub with inline SVG star
  assert.ok(html.includes(opts.starCtaText), `${relPath}: missing Star CTA "${opts.starCtaText}"`);
  assert.ok(html.includes("<polygon points="), `${relPath}: missing inline SVG star polygon`);

  // 7. macOS Gatekeeper FAQ uses /Applications/Retype.app, not ./retype
  const faqSchema = jsonLds.find((j) => j["@type"] === "FAQPage");
  assert.ok(faqSchema, `${relPath}: missing FAQPage JSON-LD`);
  const faqJsonText = JSON.stringify(faqSchema);
  assert.ok(
    faqJsonText.includes("xattr -cr /Applications/Retype.app"),
    `${relPath}: JSON-LD FAQ must reference /Applications/Retype.app`
  );
  assert.ok(
    !faqJsonText.includes("xattr -cr ./retype"),
    `${relPath}: stale xattr -cr ./retype still in JSON-LD FAQ`
  );
  const faqSectionMatch = html.match(/<section class="faq-section[\s\S]*?<\/section>/);
  assert.ok(faqSectionMatch, `${relPath}: missing faq-section`);
  assert.ok(
    faqSectionMatch[0].includes("xattr -cr /Applications/Retype.app"),
    `${relPath}: visible FAQ must reference /Applications/Retype.app`
  );
  assert.ok(
    !faqSectionMatch[0].includes("xattr -cr ./retype"),
    `${relPath}: stale xattr -cr ./retype still in visible FAQ`
  );

  // 8. Linux .deb button & version.json linuxDeb wiring present
  assert.ok(html.includes('id: "linux-deb-btn"'), `${relPath}: missing linux-deb-btn id`);
  assert.ok(html.includes('assetKey: "linuxDeb"'), `${relPath}: missing linuxDeb assetKey wiring`);

  return { html, faqSchema, faqSectionHtml: faqSectionMatch[0] };
}

test("site/index.html structure, scripts, metadata, FAQs, and CTA", () => {
  validateHtmlPage("site/index.html", { starCtaText: "<span>Star on GitHub</span>" });
});

test("site/he/index.html structure, scripts, metadata, FAQs, and Hebrew keywords", () => {
  const { html, faqSchema, faqSectionHtml } = validateHtmlPage("site/he/index.html", {
    starCtaText: "<span>כוכב ב-GitHub</span>",
  });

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

  // FAQ #2 accurately describes Setup.exe and Linux .deb + one-line script
  const faq2Schema = JSON.stringify(faqSchema.mainEntity[1]);
  assert.ok(faq2Schema.includes("Setup.exe"), "HE JSON-LD FAQ #2 missing Setup.exe");
  assert.ok(faq2Schema.includes(".deb"), "HE JSON-LD FAQ #2 missing .deb");
  assert.ok(faqSectionHtml.includes("Setup.exe"), "HE visible FAQ #2 missing Setup.exe");
  assert.ok(faqSectionHtml.includes(".deb"), "HE visible FAQ #2 missing .deb");
});

test("Linux .deb download button wires directly to version.json assets.linuxDeb in both pages", async () => {
  for (const relPath of ["site/index.html", "site/he/index.html"]) {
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
    const quickBox = dlContainer.children.find((c) => c.className === "quick-cmd-box");
    assert.ok(debBtn, `${relPath}: linux-deb-btn not rendered on Linux tab`);
    assert.equal(debBtn.href, mockManifest.assets.linuxDeb, `${relPath}: linux-deb-btn href mismatch`);
    assert.equal(debBtn.attrs.download, "retype_0.3.20_amd64.deb");
    assert.ok(quickBox, `${relPath}: quick-cmd-box (curl | sh) not rendered alongside .deb button`);
  }
});
