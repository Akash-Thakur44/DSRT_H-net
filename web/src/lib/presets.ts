export interface ShowcasePreset {
  id: string;
  label: string;
  shortLabel: string;
  languageTag: string;
  text: string;
}

export const SHOWCASE_PRESETS: ShowcasePreset[] = [
  {
    id: "english",
    label: "English Prose",
    shortLabel: "English",
    languageTag: "EN",
    text: "Dynamic chunking groups raw UTF-8 bytes into semantic representations without fixed vocabularies, allowing the main transformer to skip redundant byte steps.",
  },
  {
    id: "python",
    label: "Python Code",
    shortLabel: "Python",
    languageTag: "PY",
    text: `def route_boundary(p_t: float, threshold: float = 0.5) -> bool:\n    # Bypass main transformer when cosine similarity stays high\n    return p_t >= threshold`,
  },
  {
    id: "json",
    label: "JSON Payload",
    shortLabel: "JSON",
    languageTag: "JSON",
    text: `{\n  "model": "dsrt-hnet-0.02b-v5-preview",\n  "quantization": "INT8-dynamic",\n  "targetCompressionN": 5,\n  "zeroRuntimeEgress": true\n}`,
  },
  {
    id: "hindi",
    label: "Hindi (UTF-8)",
    shortLabel: "Hindi",
    languageTag: "HI",
    text: "भारत में कृत्रिम बुद्धिमत्ता और भाषा मॉडल बिना टोकनाइज़र के बाइट-स्तरीय प्रतिनिधित्व से सभी लिपियों को समान रूप से समझ सकते हैं।",
  },
  {
    id: "bengali",
    label: "Bengali (UTF-8)",
    shortLabel: "Bengali",
    languageTag: "BN",
    text: "বাংলা ভাষায় ডায়নামিক চাংকিং পদ্ধতি সরাসরি ইউটিএফ-৮ বাইট প্রবাহ থেকে অর্থবহ খণ্ড তৈরি করে এবং মূল নেটওয়ার্কের গণনা সাশ্রয় করে।",
  },
  {
    id: "chinese",
    label: "Chinese (UTF-8)",
    shortLabel: "Chinese",
    languageTag: "ZH",
    text: "动态分块架构直接从原始字节流中学习语义边界，无需固定词表即可大幅降低多语言文本的计算税。",
  },
];

export interface GenerationPrefixPreset {
  id: string;
  label: string;
  prefix: string;
}

export const GENERATION_PREFIX_PRESETS: GenerationPrefixPreset[] = [
  {
    id: "py_stub",
    label: "Python Function Stub",
    prefix: "def compute_adaptive_chunks(stream: bytes) -> list[int]:\n    ",
  },
  {
    id: "json_block",
    label: "JSON Block",
    prefix: '{\n  "architecture": "H-Net V5",\n  "status": "',
  },
  {
    id: "story_opener",
    label: "English Story Opener",
    prefix: "In a quiet observatory above the valley, the engineer noticed ",
  },
];
