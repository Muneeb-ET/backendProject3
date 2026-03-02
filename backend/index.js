







// backend/index.js
// Backend for Drug Interaction Checker (improved + robust OCR fuzzy detection)
// Node v18+ recommended (global fetch available). If using Node <18 uncomment node-fetch below.

const fetch = (...args) => import('node-fetch').then(({default: fetch}) => fetch(...args));

const express = require("express");
const cors = require("cors");
const mongoose = require("mongoose");
const multer = require("multer");
const Tesseract = require("tesseract.js");
const path = require("path");
const fs = require("fs");

const app = express();
const PORT = process.env.PORT || 5000;

// Middlewares
app.use(cors());
app.use(express.json());

// ---------- MongoDB ----------
const MONGODB_URI =
  process.env.MONGODB_URI ||
  "mongodb+srv://projectuser:et203076@drugcheckercluster.82earpz.mongodb.net/?appName=DrugCheckerCluster";

mongoose
  .connect(MONGODB_URI, { dbName: "drug_interaction_checker" })
  .then(() => console.log("✅ Connected to MongoDB"))
  .catch((err) => console.error("❌ MongoDB connection error:", err));

// ---------- Schemas ----------
const interactionHistorySchema = new mongoose.Schema({
  drugs: [String],
  hasInteraction: Boolean,
  overallSeverity: { type: String, default: "none" }, // ✅ ADD
  interactions: [
    {
      drug1: String,
      drug2: String,
      interaction: Boolean,
      severityAI: String,
      message: String,
    },
  ],
  checkedAt: { type: Date, default: Date.now },
  source: { type: String, default: "manual" },
  userId: { type: String, default: null },
});


const InteractionHistory = mongoose.model("InteractionHistory", interactionHistorySchema);

const patientMedicalSchema = new mongoose.Schema({
  email: { type: String, default: "" },
  age: Number,
  gender: String,
  weight: String,
  allergies: String,
  conditions: String,
  currentMeds: String,
  recentMeds: String,
  notes: String,
  createdAt: { type: Date, default: Date.now },
});

const PatientMedical = mongoose.model("PatientMedical", patientMedicalSchema);

// ---------- Load drug list (big vocabulary produced from dataset) ----------
let DRUG_LIST = [];
const drugListPath = path.join(__dirname, "drug_list.json");

function normalizeDrugEntry(s) {
  // basic normalization: trim, lowercase, remove surrounding quotes and extra punctuation
  if (!s) return "";
  let x = String(s || "").trim().toLowerCase();
  // replace multiple spaces, trim punctuation edges
  x = x.replace(/\s+/g, " ").replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, "");
  return x;
}

function loadDrugList() {
  try {
    if (!fs.existsSync(drugListPath)) {
      DRUG_LIST = [];
      console.warn("⚠️ drug_list.json not found in backend folder. OCR will have no vocabulary.");
      return;
    }

    const raw = fs.readFileSync(drugListPath, "utf8").trim();
    if (!raw) {
      DRUG_LIST = [];
      console.warn("⚠️ drug_list.json is empty.");
      return;
    }

    // Try parse JSON array
    try {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        DRUG_LIST = parsed
          .map((d) => normalizeDrugEntry(d))
          .filter(Boolean);
        DRUG_LIST = Array.from(new Set(DRUG_LIST));
        console.log(`✅ Loaded drug_list.json (parsed ${DRUG_LIST.length} entries)`);
        return;
      }
    } catch (err) {
      // not JSON — fall through to fallback parsing
    }

    // Fallback: parse as newline / CSV-ish text
    const byLine = raw
      .split(/\r?\n/)
      .map((l) => {
        const cols = l.split(",");
        if (cols.length > 1) {
          // heuristic: find the shortest non-empty cell (often drug names are short)
          const filtered = cols.map((c) => String(c || "").trim()).filter(Boolean);
          if (filtered.length === 0) return "";
          const shortest = filtered.reduce((a, b) => (a.length <= b.length ? a : b));
          return shortest;
        }
        return l;
      })
      .map((s) => normalizeDrugEntry(s))
      .filter(Boolean);

    DRUG_LIST = Array.from(new Set(byLine));
    console.log(`✅ Loaded drug_list.json (fallback parsed ${DRUG_LIST.length} entries)`);
  } catch (err) {
    console.error("❌ Error reading drug_list.json:", err);
    DRUG_LIST = [];
  }
}

loadDrugList();

// ---------- Utilities ----------
function clean(name) {
  return String(name || "").trim().toLowerCase();
}

// Levenshtein (iterative)
function levenshtein(a, b) {
  a = String(a || "");
  b = String(b || "");
  const la = a.length;
  const lb = b.length;
  if (la === 0) return lb;
  if (lb === 0) return la;
  let v0 = new Array(lb + 1);
  let v1 = new Array(lb + 1);
  for (let j = 0; j <= lb; j++) v0[j] = j;
  for (let i = 0; i < la; i++) {
    v1[0] = i + 1;
    for (let j = 0; j < lb; j++) {
      const cost = a[i] === b[j] ? 0 : 1;
      v1[j + 1] = Math.min(v1[j] + 1, v0[j + 1] + 1, v0[j] + cost);
    }
    const tmp = v0;
    v0 = v1;
    v1 = tmp;
  }
  return v0[lb];
}
function similarity(a, b) {
  a = String(a || "").toLowerCase();
  b = String(b || "").toLowerCase();
  const maxLen = Math.max(a.length, b.length);
  if (maxLen === 0) return 1;
  const dist = levenshtein(a, b);
  return 1 - dist / maxLen;
}

// PubChem fallback: check if a word is a real drug
async function isValidDrugViaPubChem(drugName) {
  try {
    const url = `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/${encodeURIComponent(drugName)}/property/CanonicalSMILES/JSON`;
    const res = await fetch(url);
    if (!res.ok) return false;

    const data = await res.json();
    return (
      data &&
      data.PropertyTable &&
      data.PropertyTable.Properties &&
      data.PropertyTable.Properties.length > 0
    );
  } catch (err) {
    return false;
  }
}

// Given OCR text, try to extract drug tokens using heuristics
function detectDrugsFromText(text) {
  const found = new Set();
  if (!text || DRUG_LIST.length === 0) return [];

  const lower = String(text).toLowerCase();

  // 1) exact substring matches using word-boundaries where possible
  for (const drug of DRUG_LIST) {
    if (!drug) continue;
    // try quick includes first
    if (lower.includes(drug)) {
      // additional check: word boundary (so "aspirin" doesn't match "aspirinsomething")
      const safeDrug = drug.replace(/[-/\\^$*+?.()|[\]{}]/g, "\\$&");
      const rx = new RegExp(`(^|[^a-z0-9])${safeDrug}([^a-z0-9]|$)`, "i");
      if (rx.test(lower)) {
        found.add(drug);
        continue;
      }
      // if includes but no boundary (rare) still add
      if (lower.includes(` ${drug} `) || lower.startsWith(drug + " ") || lower.endsWith(" " + drug)) {
        found.add(drug);
        continue;
      }
    }
  }

  // 2) token fuzzy matching and direct token equality
  const tokens = lower
    .replace(/[^a-z0-9\-\s]/gi, " ")
    .split(/\s+/)
    .map((t) => t.trim())
    .filter(Boolean);

  // index by first char for speed
  const vocabByFirst = {};
  for (const v of DRUG_LIST) {
    const k = (String(v)[0] || "").toLowerCase();
    vocabByFirst[k] = vocabByFirst[k] || [];
    vocabByFirst[k].push(v);
  }

  const FUZZY_THRESHOLD = 0.66; // tolerant for OCR noise

  for (const tokRaw of tokens) {
    const tok = tokRaw.trim();
    if (tok.length < 3) continue;

    // Check direct equality (fast)
    if (DRUG_LIST.indexOf(tok) !== -1) {
      found.add(tok);
      continue;
    }

    const first = tok[0] || "";
    let candidates = vocabByFirst[first] || [];

    if (candidates.length === 0) {
      // fallback: small slice of vocab
      candidates = DRUG_LIST.slice(0, 800);
    }

    let best = { sim: 0, drug: null };
    for (const cand of candidates) {
      const candClean = clean(cand);
      const sim = similarity(tok, candClean);
      if (sim > best.sim) {
        best.sim = sim;
        best.drug = candClean;
      }
    }

    if (best.sim >= FUZZY_THRESHOLD && best.drug) {
      found.add(best.drug);
      continue;
    }

    // try token without digits (e.g., ASA500 -> asa)
    const tokAlpha = tok.replace(/[0-9]/g, "");
    if (tokAlpha.length >= 3) {
      let best2 = { sim: 0, drug: null };
      for (const cand of candidates) {
        const sim = similarity(tokAlpha, clean(cand));
        if (sim > best2.sim) {
          best2.sim = sim;
          best2.drug = clean(cand);
        }
      }
      if (best2.sim >= FUZZY_THRESHOLD && best2.drug) {
        found.add(best2.drug);
      }
    }
  }

  return Array.from(found);
}

// --- NEW HELPER: Extract SIG and DISP across newlines ---
// --- IMPROVED HELPER: Extract SIG/DISP (Fixes "DISP" bug) ---
function extractPrescriptionDetails(text) {
  if (!text) return { sig: null, disp: null };

  // 1. Clean up the text to make it easier to parse
  // Replace multiple newlines with a single space to merge lines
  const cleanText = text.replace(/\r\n|\r|\n/g, "  "); 

  // 2. Extract SIG (Instructions)
  // Looks for SIG/DIRECTIONS... captures text... stops BEFORE it hits DISP, QTY, REFILL, DATE, etc.
  const sigMatch = cleanText.match(
    /(?:SIG|SIGNA|DIRECTIONS)\s*[:.-]?\s*([\s\S]*?)(?=\s{2,}(?:DISP|QTY|QUANTITY|REFILL|DATE|DRUG|Rx)|$)/i
  );

  // 3. Extract DISP (Quantity)
  // Looks for DISP/QTY... captures text... stops at end of string or next keyword
  const dispMatch = cleanText.match(
    /(?:DISP|QTY|QUANTITY)\s*[:.-]?\s*([\s\S]*?)(?=\s{2,}(?:REFILL|DATE|DRUG)|$)/i
  );

  return {
    sig: sigMatch ? sigMatch[1].trim() : "Not detected",
    disp: dispMatch ? dispMatch[1].trim() : "Not detected"
  };
}

// ---------- multer upload directory ----------
const uploadDir = path.join(__dirname, "uploads");
if (!fs.existsSync(uploadDir)) fs.mkdirSync(uploadDir, { recursive: true });

const upload = multer({
  dest: uploadDir,
  limits: { fileSize: 8 * 1024 * 1024 }, // 8 MB
});

// ---------- Helper: AI call (AI-ONLY MODE) ----------
async function getAIResult(drug1, drug2) {
  try {
    // Label keys correctly to match the Python 'Prescription' class
    const body = { 
      drug_a: drug1, 
      drug_b: drug2 
    };

    const res = await fetch("http://127.0.0.1:8000/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      console.warn("⚠️ AI server responded with error:", res.status);
      return { interaction: "no", severity: "none" };
    }

    const data = await res.json();

    // Map Python's 'status' (SAFE, MAJOR, etc.) to the Node.js format
    return {
      interaction: data.status === "SAFE" ? "no" : "yes",
      severity: data.status.toLowerCase(), 
    };
  } catch (err) {
    console.error("❌ AI Server Error:", err.message);
    return { interaction: "no", severity: "none" };
  }
}

// ---------- Severity Helper ----------
function calculateOverallSeverity(interactions) {
  if (!interactions || interactions.length === 0) return "none";

  let level = "none";

  for (const it of interactions) {
    if (!it.interaction) continue;

    if (it.severityAI === "major") return "major";
    if (it.severityAI === "moderate") level = "moderate";
    if (it.severityAI === "minor" && level === "none") level = "minor";
    if (it.severityAI === "unknown" && level === "none") level = "unknown";
  }

  return level;
}



// ---------- Routes ----------
app.get("/api/ping", (req, res) => {
  res.json({ ok: true, time: new Date().toISOString() });
});

// Debug: check loaded drug list & sample
app.get("/api/debug-druglist", (req, res) => {
  const sample = DRUG_LIST.slice(0, 20);
  const hasAspirin = DRUG_LIST.includes("aspirin");
  const hasWarfarin = DRUG_LIST.includes("warfarin");
  res.json({ count: DRUG_LIST.length, sample, hasAspirin, hasWarfarin });
});

// Debug: detect on arbitrary text (POST JSON: { "text": "Aspirin\nWarfarin" })
app.post("/api/debug-detect", (req, res) => {
  try {
    const { text } = req.body || {};
    const detected = detectDrugsFromText(text || "");
    // Also return token list so you can inspect
    const tokens = String(text || "")
      .toLowerCase()
      .replace(/[^a-z0-9\-\s]/gi, " ")
      .split(/\s+/)
      .filter(Boolean);
    res.json({ tokens, detected });
  } catch (err) {
    res.status(500).json({ error: String(err) });
  }
});

// Save medical history
app.post("/api/medical-history", async (req, res) => {
  try {
    const body = req.body || {};
    const doc = await PatientMedical.create({
      email: body.email || "",
      age: body.age,
      gender: body.gender,
      weight: body.weight,
      allergies: body.allergies,
      conditions: body.conditions,
      currentMeds: body.currentMeds,
      recentMeds: body.recentMeds,
      notes: body.notes,
    });

    return res.status(201).json({ message: "Medical history saved", data: doc });
  } catch (err) {
    console.error("❌ Medical history save error:", err);
    return res.status(500).json({ error: "Failed to save medical history" });
  }
});

// Manual check
app.post("/api/check", async (req, res) => {
  try {
    const { drugs } = req.body;
    if (!Array.isArray(drugs) || drugs.length < 2) {
      return res.status(400).json({ error: "Please send at least two drug names." });
    }

    const list = drugs.map(clean).filter((d) => d.length > 0);
    const interactions = [];

    for (let i = 0; i < list.length; i++) {
      for (let j = i + 1; j < list.length; j++) {
        const d1 = list[i];
        const d2 = list[j];

     const ai = await getAIResult(d1, d2);

// ✅ SAFE DECISION LOGIC
if (ai.interaction !== "yes" && ai.interaction !== "no") {
  throw new Error("Invalid AI response");
}

interactions.push({
  drug1: d1,
  drug2: d2,
  interaction: ai.interaction === "yes",
  severityAI: ai.severity,
  message:
    ai.interaction === "yes"
      ? `AI detected interaction (${ai.severity}).`
      : "AI predicts no interaction.",
});






      }
    }

const hasAnyInteraction = interactions.some((it) => it.interaction === true);
const overallSeverity = calculateOverallSeverity(interactions);



    const saved = await InteractionHistory.create({
      drugs: list,
      hasInteraction: hasAnyInteraction,
overallSeverity, 
      interactions,
      source: "manual",
      userId: null,
    });

    console.log("💾 Saved manual check history id:", saved._id.toString());

    return res.json({
      hasInteraction: hasAnyInteraction,
      overallSeverity,
      summary: hasAnyInteraction ? "AI detected one or more interactions." : "AI detected no significant interactions.",
      interactions,
    });
  } catch (err) {
    console.error("❌ /api/check error:", err);
    return res.status(500).json({ error: "Internal server error" });
  }
});

// OCR image upload + check
app.post("/api/check-image", upload.single("prescription"), async (req, res) => {
  const uploadedPath = req.file ? req.file.path : null;
  try {
    if (!req.file) {
      return res.status(400).json({ error: "No file uploaded" });
    }

    const ocrResult = await Tesseract.recognize(req.file.path, "eng", { logger: () => {} });
    const text = (ocrResult && ocrResult.data && ocrResult.data.text) || "";

    if (!text || text.trim().length === 0) {
      const saved = await InteractionHistory.create({
        drugs: [],
        hasInteraction: false,
        interactions: [],
        source: "ocr",
      });
      if (uploadedPath) fs.unlink(uploadedPath, () => {});
      return res.json({
        ocrText: text,
        drugsDetected: [],
        hasInteraction: false,
        summary: "No text detected in image.",
        interactions: [],
      });
    }

let detected = detectDrugsFromText(text);
let uniqueDrugs = [...new Set(detected)];

/* 🔹 PUBCHEM FALLBACK (ONLY IF NOTHING FOUND) */
if (uniqueDrugs.length === 0) {
  const tokens = text
    .toLowerCase()
    .replace(/[^a-z0-9\-\s]/gi, " ")
    .split(/\s+/)
    .filter(Boolean);

  for (const tok of tokens) {
    if (tok.length < 3) continue;

    const ok = await isValidDrugViaPubChem(tok);
    if (ok) uniqueDrugs.push(tok);
  }

  uniqueDrugs = [...new Set(uniqueDrugs)];
}


    // --- START CHANGE: Extract SIG/DISP ---
    const { sig, disp } = extractPrescriptionDetails(text);
    // --- END CHANGE ---

    if (uniqueDrugs.length < 2) {
      const saved = await InteractionHistory.create({
        drugs: uniqueDrugs,
        hasInteraction: false,
        interactions: [],
        source: "ocr",
      });
      if (uploadedPath) fs.unlink(uploadedPath, () => {});
      return res.json({
        ocrText: text,
        drugsDetected: uniqueDrugs,
        hasInteraction: false,
        summary: "Not enough identifiable medicines in the image.",
        interactions: [],
      });
    }

    const interactions = [];
    let hasAnyInteraction = false;

    for (let i = 0; i < uniqueDrugs.length; i++) {
      for (let j = i + 1; j < uniqueDrugs.length; j++) {
        const d1 = uniqueDrugs[i];
        const d2 = uniqueDrugs[j];

       const ai = await getAIResult(d1, d2);

// ✅ SAFE DECISION LOGIC
if (ai.interaction !== "yes" && ai.interaction !== "no") {
  throw new Error("Invalid AI response");
}

if (ai.interaction === "yes") hasAnyInteraction = true;

interactions.push({
  drug1: d1,
  drug2: d2,
  interaction: ai.interaction === "yes",
  severityAI: ai.severity,
  message:
    ai.interaction === "yes"
      ? `AI detected interaction (${ai.severity}).`
      : "AI predicts no interaction.",
});



      }
    }
  const overallSeverity = calculateOverallSeverity(interactions);


    const saved = await InteractionHistory.create({
      drugs: uniqueDrugs,
      hasInteraction: hasAnyInteraction,
overallSeverity,
      interactions,
      source: "ocr",
      userId: null,
    });
    
    console.log("📸 OCR Check saved. ID:", saved._id.toString(), "| Drugs:", uniqueDrugs);
    if (uploadedPath) fs.unlink(uploadedPath, () => {});

   return res.json({
  ocrText: text,
  drugsDetected: uniqueDrugs,
  sig,
  disp,
  hasInteraction: hasAnyInteraction,
  overallSeverity,
  summary: hasAnyInteraction
    ? `AI detected ${overallSeverity} interaction(s).`
    : "AI detected no interactions.",
  interactions,
});

  } catch (err) {
    console.error("❌ /api/check-image error:", err);
    if (uploadedPath) fs.unlink(uploadedPath, () => {});
    return res.status(500).json({ error: "OCR processing failed", details: err.message || String(err) });
  }
});

// Get recent history
// Get full history + exact stats
// Get full history + exact stats
app.get("/api/history", async (req, res) => {
  try {
    const rows = await InteractionHistory.find()
      .sort({ checkedAt: -1 })
      .lean();

    const total = await InteractionHistory.countDocuments();
    const major = await InteractionHistory.countDocuments({ overallSeverity: "major" });
    const moderate = await InteractionHistory.countDocuments({ overallSeverity: "moderate" });
    const minor = await InteractionHistory.countDocuments({ overallSeverity: "minor" });

    res.json({
      history: rows,
      stats: {
        total,
        major,
        moderate,
        minor
      }
    });

  } catch (err) {
    console.error("❌ /api/history error:", err);
    res.status(500).json({ error: "Failed to fetch history" });
  }
});
// Serve frontend in production (optional)
const frontendDist = path.join(__dirname, "..", "frontend", "dist");
if (fs.existsSync(frontendDist)) {
  app.use(express.static(frontendDist));
  app.get("*", (req, res) => {
    res.sendFile(path.join(frontendDist, "index.html"));
  });
} else {
  console.log("⚠️ Frontend dist not found at:", frontendDist);
  console.log("   Build frontend with: cd ../frontend && npm run build");
}

// Start server
app.listen(PORT, () => {
  console.log(`🚀 Backend running at http://localhost:${PORT}`);
  console.log("ML server expected at: http://127.0.0.1:8000/predict");

});



