/**
 * Benchmark: vec-position chunk selection vs keyword-based chunk selection.
 *
 * Tests whether using the vector match position (chunkPos from searchVec)
 * picks better chunks than the keyword-counting fallback.
 *
 * Strategy: create a long document with multiple distinct sections.
 * Query for a concept that appears in one section using different vocabulary.
 * The vec search should match the right chunk semantically even when
 * keyword overlap is low.
 */

import { describe, test, expect, beforeAll, afterAll } from "vitest";
import { mkdtempSync, rmSync, writeFileSync } from "fs";
import { join } from "path";
import { tmpdir } from "os";
import { createHash } from "crypto";

const tempDir = mkdtempSync(join(tmpdir(), "qmd-chunk-bench-"));
process.env.INDEX_PATH = join(tempDir, "bench.sqlite");

import {
  createStore,
  searchVec,
  searchFTS,
  insertDocument,
  insertContent,
  insertEmbedding,
  chunkDocument,
  chunkDocumentByTokens,
  reciprocalRankFusion,
  DEFAULT_EMBED_MODEL,
  INTENT_WEIGHT_CHUNK,
  type RankedResult,
} from "../src/store";
import {
  getDefaultLlamaCpp,
  formatDocForEmbedding,
  formatQueryForEmbedding,
  disposeDefaultLlamaCpp,
} from "../src/llm";
import { extractIntentTerms } from "../src/store";

// A long document with 5 very distinct sections.
// Each section is ~800-1000 chars to ensure multiple chunks.
const LONG_DOC = `# Company Operations Handbook

## Section 1: Office Facilities

The main headquarters is located at 100 Innovation Drive. The building has three floors
with a total capacity of 450 employees. The ground floor houses the cafeteria, reception,
and two large conference rooms named Summit and Valley. The second floor contains the
engineering department with an open office layout and six huddle rooms. The third floor
is for the executive team, legal, and finance departments. Parking is available in the
underground garage with 200 spots. Bicycle storage is near the east entrance. Building
access requires badge scanning at all entry points. The HVAC system is centrally controlled
and maintains temperature between 68-72°F. Maintenance requests should be filed through
the facilities portal. The cleaning crew operates between 7pm and 11pm daily.
Visitors must sign in at reception and wear visible guest badges at all times.
The building is equipped with backup generators for power outages.

## Section 2: Revenue Recognition and Financial Reporting

Revenue is recognized when performance obligations are satisfied according to ASC 606.
For subscription services, revenue is recognized ratably over the subscription period.
For one-time license sales, revenue is recognized at the point of delivery when the
customer obtains control. Multi-element arrangements are allocated based on standalone
selling prices. Variable consideration (discounts, rebates) is estimated using the
expected value method and constrained to the extent it is probable that a significant
reversal will not occur. Contract costs are capitalized when recoverable and amortized
over the expected customer life. Deferred revenue represents payments received in advance
of performance. The finance team prepares quarterly reports following GAAP standards.
Annual audits are conducted by Ernst & Young. Revenue forecasts use a bottoms-up model
by product line. The ASC 842 standard governs lease accounting with right-of-use assets.
Commission expenses are amortized over the expected benefit period per ASC 340-40.

## Section 3: Employee Wellness and Mental Health Resources

The company offers comprehensive mental health support through our Employee Assistance
Program (EAP). All employees have access to 12 free counseling sessions per year through
Lyra Health. Mindfulness workshops are held every Wednesday at noon in the Zen room.
The quiet room on the second floor is available for meditation or personal time during
work hours. Managers receive training on recognizing signs of burnout and how to have
supportive conversations. Flexible scheduling is available for employees managing
chronic conditions. The wellness stipend of $500 per year covers gym memberships,
fitness classes, or wellness apps. Annual health screenings are provided on-site in October.
The peer support network connects employees who have volunteered to listen and provide
informal support. Crisis resources including the 988 Suicide and Crisis Lifeline are
posted in all break rooms. Work-life balance is assessed through anonymous quarterly surveys.

## Section 4: Incident Response and Security Protocols

When a security incident is detected, the on-call engineer must acknowledge within 15
minutes and begin triage. Severity levels range from SEV-1 (data breach, full outage)
to SEV-4 (minor degradation). SEV-1 and SEV-2 incidents require immediate escalation
to the VP of Engineering and the CISO. Communication during incidents flows through a
dedicated Slack channel named #incident-[ID]. Post-incident reviews (PIRs) must be
completed within 5 business days. The root cause analysis uses the "5 whys" technique
and documents contributing factors, timeline, and remediation steps. Penetration testing
is conducted quarterly by an external firm. All production access requires MFA and is
logged. The disaster recovery plan specifies RPO of 1 hour and RTO of 4 hours for
critical services. Backup verification tests run monthly. Security awareness training
is mandatory for all employees annually, covering phishing, social engineering, and
safe data handling practices.

## Section 5: International Expansion and Localization Strategy

The company is expanding into EMEA and APAC markets in fiscal year 2025. The initial
target countries are Germany, United Kingdom, Japan, and Australia. Localization involves
translating the product UI, documentation, and marketing materials into German, Japanese,
and British English. Payment processing will integrate with local providers: SEPA for
Europe, Konbini for Japan, and BPAY for Australia. Legal compliance requires GDPR
adherence for European markets and APPI for Japan. Local entities will be established
in each jurisdiction for tax purposes. The go-to-market strategy uses channel partners
in each region rather than direct sales initially. Pricing will be adapted to local
purchasing power using the Big Mac Index as a rough guide. Customer support will be
provided in local languages during local business hours through a combination of
in-region staff and AI-powered translation tools. Cultural adaptation extends beyond
language to include date formats, currency symbols, and color preferences in the UI.
`;

// Queries designed so the relevant section uses DIFFERENT vocabulary
const benchQueries = [
  {
    query: "how do we handle money coming in from customers",
    expectedSection: "Section 2",  // Revenue Recognition - but query says "money coming in" not "revenue"
    description: "vocabulary mismatch: 'money coming in' vs 'revenue recognition'",
  },
  {
    query: "what support do we have for stressed out employees",
    expectedSection: "Section 3",  // Wellness - but query says "stressed out" not "mental health"
    description: "vocabulary mismatch: 'stressed out' vs 'mental health/burnout'",
  },
  {
    query: "what happens when we get hacked",
    expectedSection: "Section 4",  // Incident Response - but query says "hacked" not "security incident"
    description: "vocabulary mismatch: 'hacked' vs 'security incident'",
  },
  {
    query: "selling our product in other countries",
    expectedSection: "Section 5",  // International Expansion - but query says "selling in other countries"
    description: "vocabulary mismatch: 'selling in other countries' vs 'international expansion'",
  },
  {
    query: "where do people park their cars",
    expectedSection: "Section 1",  // Office Facilities - but query says "park cars" not "garage"
    description: "vocabulary mismatch: 'park cars' vs 'underground garage'",
  },
];

// Keyword-based chunk selection (the old way)
function keywordChunkSelection(
  body: string,
  query: string,
  intent?: string
): { bestIdx: number; chunks: { text: string; pos: number }[] } {
  const chunks = chunkDocument(body);
  const queryTerms = query.toLowerCase().split(/\s+/).filter(t => t.length > 2);
  const intentTerms = intent ? extractIntentTerms(intent) : [];

  let bestIdx = 0;
  let bestScore = -1;
  for (let i = 0; i < chunks.length; i++) {
    const chunkLower = chunks[i]!.text.toLowerCase();
    let score = queryTerms.reduce((acc, term) => acc + (chunkLower.includes(term) ? 1 : 0), 0);
    for (const term of intentTerms) {
      if (chunkLower.includes(term)) score += INTENT_WEIGHT_CHUNK;
    }
    if (score > bestScore) { bestScore = score; bestIdx = i; }
  }
  return { bestIdx, chunks };
}

// Vec-position chunk selection (the new way)
function vecPositionChunkSelection(
  body: string,
  chunkPos: number
): { bestIdx: number; chunks: { text: string; pos: number }[] } {
  const chunks = chunkDocument(body);
  let bestIdx = 0;
  for (let i = 0; i < chunks.length; i++) {
    const chunkEnd = chunks[i]!.pos + chunks[i]!.text.length;
    if (chunkPos >= chunks[i]!.pos && chunkPos < chunkEnd) {
      bestIdx = i;
      break;
    }
  }
  return { bestIdx, chunks };
}

describe.skipIf(!!process.env.CI)("Chunk Selection Benchmark", () => {
  let store: ReturnType<typeof createStore>;

  beforeAll(async () => {
    store = createStore();
    const db = store.db;
    const llm = getDefaultLlamaCpp();

    const hash = createHash("sha256").update(LONG_DOC).digest("hex").slice(0, 12);
    const now = new Date().toISOString();
    const title = "Company Operations Handbook";

    insertContent(db, hash, LONG_DOC, now);
    insertDocument(db, "bench", "handbook.md", title, hash, now, now);

    // Embed chunks
    store.ensureVecTable(768);
    const chunks = await chunkDocumentByTokens(LONG_DOC);
    console.log(`\n  Document has ${chunks.length} chunks:`);
    for (let seq = 0; seq < chunks.length; seq++) {
      const chunk = chunks[seq]!;
      const preview = chunk.text.slice(0, 60).replace(/\n/g, " ");
      console.log(`    Chunk ${seq}: pos=${chunk.pos}, tokens=${chunk.tokens}, "${preview}..."`);
      const formatted = formatDocForEmbedding(chunk.text, title);
      const result = await llm.embed(formatted, { model: DEFAULT_EMBED_MODEL, isQuery: false });
      if (result?.embedding) {
        insertEmbedding(db, hash, seq, chunk.pos, new Float32Array(result.embedding), DEFAULT_EMBED_MODEL, now);
      }
    }
  }, 120000);

  afterAll(async () => {
    store.close();
    await disposeDefaultLlamaCpp();
    rmSync(tempDir, { recursive: true, force: true });
  });

  test("compare chunk selection methods", async () => {
    const db = store.db;
    const llm = getDefaultLlamaCpp();

    let keywordWins = 0;
    let vecPosWins = 0;
    let ties = 0;

    console.log("\n  ═══════════════════════════════════════════════════════");
    console.log("  CHUNK SELECTION BENCHMARK: keyword vs vec-position");
    console.log("  ═══════════════════════════════════════════════════════\n");

    for (const { query, expectedSection, description } of benchQueries) {
      // Get vec results with chunkPos
      const vecResults = await searchVec(db, query, DEFAULT_EMBED_MODEL, 5);
      const topVecResult = vecResults[0];
      if (!topVecResult) {
        console.log(`  SKIP: "${query}" - no vec results`);
        continue;
      }

      const body = topVecResult.body;
      const chunkPos = topVecResult.chunkPos;

      // Method 1: keyword counting
      const keyword = keywordChunkSelection(body, query);
      const keywordChunkText = keyword.chunks[keyword.bestIdx]!.text;
      const keywordHasSection = keywordChunkText.includes(expectedSection);

      // Method 2: vec position
      const vecPos = chunkPos !== undefined
        ? vecPositionChunkSelection(body, chunkPos)
        : keyword; // fallback if no chunkPos
      const vecPosChunkText = vecPos.chunks[vecPos.bestIdx]!.text;
      const vecPosHasSection = vecPosChunkText.includes(expectedSection);

      // Score
      if (vecPosHasSection && !keywordHasSection) {
        vecPosWins++;
      } else if (keywordHasSection && !vecPosHasSection) {
        keywordWins++;
      } else {
        ties++;
      }

      const keywordPreview = keywordChunkText.slice(0, 80).replace(/\n/g, " ");
      const vecPosPreview = vecPosChunkText.slice(0, 80).replace(/\n/g, " ");

      console.log(`  Query: "${query}"`);
      console.log(`  ${description}`);
      console.log(`  Expected: ${expectedSection}`);
      console.log(`  Keyword → chunk ${keyword.bestIdx}: ${keywordHasSection ? "✓ CORRECT" : "✗ WRONG"} "${keywordPreview}..."`);
      console.log(`  VecPos  → chunk ${vecPos.bestIdx}: ${vecPosHasSection ? "✓ CORRECT" : "✗ WRONG"} "${vecPosPreview}..."`);
      console.log();
    }

    console.log("  ───────────────────────────────────────────────────────");
    console.log(`  Results: vecPos wins=${vecPosWins}, keyword wins=${keywordWins}, ties=${ties}`);
    console.log("  ───────────────────────────────────────────────────────\n");

    // The vec position approach should win or tie on every query
    expect(keywordWins).toBe(0);
  }, 120000);
});
