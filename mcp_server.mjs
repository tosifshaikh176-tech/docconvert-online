#!/usr/bin/env node
/**
 * DocConvert Model Context Protocol (MCP) Server (stdio JSON-RPC 2.0, ESM).
 * Exposes Indian govt exam photo/signature specs lookup, deterministic EMI / GST /
 * FY 2026-27 Salary / BMI calculators, and sparse-vector semantic chunk search.
 */
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WEB_DIR = path.join(__dirname, '..');
const AI_DIR = path.join(WEB_DIR, 'ai');

const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'in',
  'is', 'it', 'its', 'of', 'on', 'or', 'that', 'the', 'to', 'was', 'were',
  'will', 'with', 'this', 'these', 'you', 'your', 'can', 'via', 'per', 'all',
  'without', 'into', 'how', 'what', 'why',
]);

function readJsonSafe(filePath, fallback) {
  try {
    if (fs.existsSync(filePath)) return JSON.parse(fs.readFileSync(filePath, 'utf8'));
  } catch {}
  return fallback;
}

function readTextSafe(filePath, fallback = '') {
  try {
    if (fs.existsSync(filePath)) return fs.readFileSync(filePath, 'utf8');
  } catch {}
  return fallback;
}

function buildSparseVector(text, maxTerms = 24) {
  const tokens = String(text || '')
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, ' ')
    .split(/\s+/)
    .filter((t) => t.length >= 2 && !STOPWORDS.has(t));

  const tf = new Map();
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    tf.set(t, (tf.get(t) || 0) + 1);
    if (i + 1 < tokens.length) {
      const bi = `${t}_${tokens[i + 1]}`;
      tf.set(bi, (tf.get(bi) || 0) + 0.65);
    }
  }

  const top = [...tf.entries()].sort((a, b) => b[1] - a[1]).slice(0, maxTerms);
  const norm = Math.sqrt(top.reduce((s, [, w]) => s + w * w, 0)) || 1;
  const vec = {};
  for (const [term, w] of top) vec[term] = Number((w / norm).toFixed(4));
  return vec;
}

function cosineSimilarity(vecA, vecB) {
  let dot = 0;
  for (const [k, w] of Object.entries(vecA)) {
    if (vecB[k]) dot += w * vecB[k];
  }
  return dot;
}

const TOOLS = [
  {
    name: 'get_exam_photo_specs',
    description: 'Lookup official pixel dimensions, KB limits, DPI, and format for Indian govt exams (SSC, UPSC, MPSC, IBPS, NSDL PAN, Passport, NEET).',
    inputSchema: {
      type: 'object',
      properties: {
        examQuery: { type: 'string', description: 'Optional exam name filter like PAN, SSC, UPSC, MPSC, IBPS, Passport, NEET' },
      },
    },
  },
  {
    name: 'calculate_emi',
    description: 'Calculate Indian Loan EMI comparing Reducing-Balance bank loans vs Flat Interest schemes.',
    inputSchema: {
      type: 'object',
      properties: {
        principal: { type: 'number', description: 'Loan amount in INR (e.g., 500000)' },
        annualRatePercent: { type: 'number', description: 'Annual interest rate % (e.g., 9.5)' },
        tenureMonths: { type: 'number', description: 'Tenure in months (e.g., 60)' },
      },
      required: ['principal', 'annualRatePercent', 'tenureMonths'],
    },
  },
  {
    name: 'calculate_gst',
    description: 'Calculate Indian GST (5%, 12%, 18%, 28%) with inclusive or exclusive mode and CGST+SGST / IGST breakdown.',
    inputSchema: {
      type: 'object',
      properties: {
        amount: { type: 'number', description: 'Input amount in INR' },
        ratePercent: { type: 'number', description: 'GST slab e.g. 5, 12, 18, 28' },
        mode: { type: 'string', enum: ['exclusive', 'inclusive'], description: 'Add GST (exclusive) or extract GST (inclusive)' },
      },
      required: ['amount', 'ratePercent'],
    },
  },
  {
    name: 'calculate_inhand_salary',
    description: 'Estimate monthly & annual Indian in-hand salary from CTC (FY 2026-27 New Tax Regime + standard EPF & Professional Tax).',
    inputSchema: {
      type: 'object',
      properties: {
        annualCtc: { type: 'number', description: 'Annual CTC in INR (e.g., 800000)' },
        epfMonthlyCap: { type: 'boolean', description: 'True to cap employee EPF at Rs 1800/mo, false for 12% of 50% Basic' },
      },
      required: ['annualCtc'],
    },
  },
  {
    name: 'calculate_bmi',
    description: 'Calculate Body Mass Index (BMI) with Asian-Indian and WHO categories.',
    inputSchema: {
      type: 'object',
      properties: {
        weightKg: { type: 'number', description: 'Weight in kilograms' },
        heightCm: { type: 'number', description: 'Height in centimeters' },
      },
      required: ['weightKg', 'heightCm'],
    },
  },
  {
    name: 'semantic_search_chunks',
    description: 'Search DocConvert PDF tools, photo/signature presets, OCR scanner specs, and financial guides using sparse cosine similarity.',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Natural language question or keyword' },
        topK: { type: 'number', description: 'Max chunks to return (default 5)' },
      },
      required: ['query'],
    },
  },
];

const RESOURCES = [
  { uri: 'docconvert://llms.txt', name: 'DocConvert LLM Index', mimeType: 'text/plain', description: 'Curated Markdown overview of DocConvert tools and calculators.' },
  { uri: 'docconvert://llms-full.txt', name: 'DocConvert Complete Specs Handbook', mimeType: 'text/plain', description: 'Full technical reference for Indian exam photo rules, PDF tools, and formulas.' },
  { uri: 'docconvert://specs/indian-exams', name: 'Indian Exam Photo & Signature JSON', mimeType: 'application/json', description: 'Structured pixel/KB/DPI matrix for Indian recruitment & PAN portals.' },
];

function handleToolCall(name, args = {}) {
  if (name === 'get_exam_photo_specs') {
    const specs = readJsonSafe(path.join(AI_DIR, 'specs.json'), { examPhotoAndSignatureSpecs: [] });
    const q = String(args.examQuery || '').trim().toLowerCase();
    const list = (specs.examPhotoAndSignatureSpecs || []).filter((item) => {
      if (!q) return true;
      return `${item.exam} ${item.photoPixels} ${item.format}`.toLowerCase().includes(q);
    });
    return { content: [{ type: 'text', text: JSON.stringify({ count: list.length, specs: list, calculatorUrl: 'https://docconvert.online/government-photo-resizer' }, null, 2) }] };
  }

  if (name === 'calculate_emi') {
    const P = Number(args.principal);
    const annual = Number(args.annualRatePercent);
    const n = Number(args.tenureMonths);
    if (!(P > 0 && annual >= 0 && n > 0)) {
      return { isError: true, content: [{ type: 'text', text: 'Invalid principal, annualRatePercent, or tenureMonths.' }] };
    }
    const r = annual / 12 / 100;
    const reducingEmi = r === 0 ? P / n : (P * r * Math.pow(1 + r, n)) / (Math.pow(1 + r, n) - 1);
    const reducingTotal = reducingEmi * n;
    const flatTotalInterest = P * (annual / 100) * (n / 12);
    const flatEmi = (P + flatTotalInterest) / n;
    return {
      content: [
        {
          type: 'text',
          text: JSON.stringify(
            {
              principal: P,
              annualRatePercent: annual,
              tenureMonths: n,
              reducingBalance: {
                monthlyEmi: Math.round(reducingEmi),
                totalInterest: Math.round(reducingTotal - P),
                totalPayable: Math.round(reducingTotal),
              },
              flatRateComparison: {
                monthlyEmi: Math.round(flatEmi),
                totalInterest: Math.round(flatTotalInterest),
                totalPayable: Math.round(P + flatTotalInterest),
              },
              toolUrl: 'https://docconvert.online/emi-calculator',
            },
            null,
            2
          ),
        },
      ],
    };
  }

  if (name === 'calculate_gst') {
    const amount = Number(args.amount);
    const rate = Number(args.ratePercent);
    const mode = args.mode === 'inclusive' ? 'inclusive' : 'exclusive';
    if (!(amount >= 0 && rate >= 0)) {
      return { isError: true, content: [{ type: 'text', text: 'Invalid amount or ratePercent.' }] };
    }
    let basePrice;
    let gstAmount;
    let totalPrice;
    if (mode === 'inclusive') {
      basePrice = amount / (1 + rate / 100);
      gstAmount = amount - basePrice;
      totalPrice = amount;
    } else {
      basePrice = amount;
      gstAmount = amount * (rate / 100);
      totalPrice = basePrice + gstAmount;
    }
    return {
      content: [
        {
          type: 'text',
          text: JSON.stringify(
            {
              mode,
              ratePercent: rate,
              basePrice: Number(basePrice.toFixed(2)),
              gstAmount: Number(gstAmount.toFixed(2)),
              cgst: Number((gstAmount / 2).toFixed(2)),
              sgst: Number((gstAmount / 2).toFixed(2)),
              igst: Number(gstAmount.toFixed(2)),
              totalPrice: Number(totalPrice.toFixed(2)),
              toolUrl: 'https://docconvert.online/gst-calculator',
            },
            null,
            2
          ),
        },
      ],
    };
  }

  if (name === 'calculate_inhand_salary') {
    const ctc = Number(args.annualCtc);
    if (!(ctc > 0)) {
      return { isError: true, content: [{ type: 'text', text: 'Invalid annualCtc.' }] };
    }
    const basicAnnual = ctc * 0.5;
    const empEpfAnnual = args.epfMonthlyCap ? 1800 * 12 : basicAnnual * 0.12;
    const profTaxAnnual = 2400;
    const stdDed = 75000;
    const taxable = Math.max(0, ctc - stdDed - empEpfAnnual);
    let tax = 0;
    if (taxable > 1200000) {
      const slabs = [
        [400000, 0],
        [400000, 0.05],
        [400000, 0.1],
        [400000, 0.15],
        [400000, 0.2],
        [400000, 0.25],
      ];
      let rem = taxable;
      for (const [span, r] of slabs) {
        const chunk = Math.min(rem, span);
        tax += chunk * r;
        rem -= chunk;
        if (rem <= 0) break;
      }
      if (rem > 0) tax += rem * 0.3;
      tax *= 1.04;
    }
    const annualInHand = ctc - empEpfAnnual * 2 - profTaxAnnual - tax;
    return {
      content: [
        {
          type: 'text',
          text: JSON.stringify(
            {
              annualCtc: ctc,
              regime: 'FY 2026-27 New Tax Regime Estimate',
              annualTaxWithCess: Math.round(tax),
              annualEmployeeEpf: Math.round(empEpfAnnual),
              estimatedMonthlyInHand: Math.round(annualInHand / 12),
              toolUrl: 'https://docconvert.online/salary-calculator',
            },
            null,
            2
          ),
        },
      ],
    };
  }

  if (name === 'calculate_bmi') {
    const weightKg = Number(args.weightKg);
    const heightCm = Number(args.heightCm);
    if (!(weightKg > 0 && heightCm > 0)) {
      return { isError: true, content: [{ type: 'text', text: 'Invalid weightKg or heightCm.' }] };
    }
    const hM = heightCm / 100;
    const bmi = Number((weightKg / (hM * hM)).toFixed(2));
    const whoCategory = bmi < 18.5 ? 'Underweight' : bmi < 25 ? 'Normal' : bmi < 30 ? 'Overweight' : 'Obese';
    const indianCategory = bmi < 18.5 ? 'Underweight' : bmi < 23 ? 'Normal (Asian-Indian)' : bmi < 25 ? 'Overweight (Asian-Indian)' : 'Obese (Asian-Indian)';
    return {
      content: [
        {
          type: 'text',
          text: JSON.stringify({ bmi, whoCategory, indianCategory, toolUrl: 'https://docconvert.online/bmi-calculator' }, null, 2),
        },
      ],
    };
  }

  if (name === 'semantic_search_chunks') {
    const q = String(args.query || '').trim();
    const topK = Math.min(15, Math.max(1, Number(args.topK || 5)));
    const corpus = readJsonSafe(path.join(AI_DIR, 'chunks.json'), { chunks: [] });
    const qVec = buildSparseVector(q, 24);
    const ranked = (corpus.chunks || [])
      .map((c) => ({
        score: Number(cosineSimilarity(qVec, c.sparseVector || {}).toFixed(4)),
        id: c.id,
        url: c.url,
        entity: c.entity,
        topic: c.topic,
        chunkText: c.chunkText,
      }))
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);
    return { content: [{ type: 'text', text: JSON.stringify({ query: q, results: ranked }, null, 2) }] };
  }

  return { isError: true, content: [{ type: 'text', text: `Unknown tool: ${name}` }] };
}

function send(msg) {
  process.stdout.write(`${JSON.stringify(msg)}\n`);
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let req;
  try {
    req = JSON.parse(trimmed);
  } catch {
    send({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } });
    return;
  }

  const { id, method, params } = req;
  if (method && method.startsWith('notifications/')) return;

  try {
    if (method === 'initialize') {
      send({
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: params?.protocolVersion || '2024-11-05',
          capabilities: { tools: {}, resources: {} },
          serverInfo: { name: 'docconvert-mcp', version: '1.0.0' },
        },
      });
      return;
    }
    if (method === 'ping') {
      send({ jsonrpc: '2.0', id, result: {} });
      return;
    }
    if (method === 'tools/list') {
      send({ jsonrpc: '2.0', id, result: { tools: TOOLS } });
      return;
    }
    if (method === 'tools/call') {
      send({ jsonrpc: '2.0', id, result: handleToolCall(params?.name, params?.arguments || {}) });
      return;
    }
    if (method === 'resources/list') {
      send({ jsonrpc: '2.0', id, result: { resources: RESOURCES } });
      return;
    }
    if (method === 'resources/read') {
      const uri = params?.uri || '';
      if (uri === 'docconvert://llms.txt') {
        send({ jsonrpc: '2.0', id, result: { contents: [{ uri, mimeType: 'text/plain', text: readTextSafe(path.join(WEB_DIR, 'llms.txt')) }] } });
        return;
      }
      if (uri === 'docconvert://llms-full.txt') {
        send({ jsonrpc: '2.0', id, result: { contents: [{ uri, mimeType: 'text/plain', text: readTextSafe(path.join(WEB_DIR, 'llms-full.txt')) }] } });
        return;
      }
      if (uri === 'docconvert://specs/indian-exams') {
        send({ jsonrpc: '2.0', id, result: { contents: [{ uri, mimeType: 'application/json', text: readTextSafe(path.join(AI_DIR, 'specs.json'), '{}') }] } });
        return;
      }
      send({ jsonrpc: '2.0', id, error: { code: -32602, message: `Unknown resource: ${uri}` } });
      return;
    }
    send({ jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${method}` } });
  } catch (err) {
    send({ jsonrpc: '2.0', id, error: { code: -32603, message: err.message || 'Internal error' } });
  }
});

