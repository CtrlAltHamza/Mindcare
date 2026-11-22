// web/src/i18n.js — English + Urdu strings (N2). NATIVE-SPEAKER REVIEW of the Urdu text is a TODO (ask a psychiatrist/psychologist in S1).
export const LANGS = { en: { label: 'English', dir: 'ltr' }, ur: { label: 'اردو', dir: 'rtl' } };
export const HELPLINE = '0311-7786264';   // number comes from the backend config; CONFIRM it with the psychiatrist (session S1)

export const STRINGS = {
  en: {
    app_title: 'MindCare', tagline: 'A private space to check in with how you feel',
    consent_title: 'Your consent',
    consent_body: 'Your text, voice or photo is sent to the MindCare server for analysis. Chat replies may be written by an external AI service. MindCare supports early screening only — it is not a medical diagnosis.',
    consent_keep: 'Allow my files to be kept for system evaluation (optional)', accept: 'I agree — continue',
    tab_text: 'Text', tab_voice: 'Voice', tab_camera: 'Camera',
    placeholder: 'Write how you are feeling…', analyze: 'Analyse', analysing: 'Analysing…',
    record: 'Record', stop: 'Stop', recording: 'Recording…', capture: 'Take photo', voice_hint: 'Speak for 5–30 seconds in Urdu or English.',
    result_title: 'Result', confidence: 'Confidence: {pct}%', used: 'Sources used',
    state_normal: 'Calm / neutral', state_happy: 'Positive', state_sad: 'Low mood', state_angry: 'Anger', state_frustrated: 'Frustration',
    state_anxious: 'Anxiety / worry', state_crisis: 'You may need support right now', state_uncertain: 'Not sure',
    mod_text: 'Text', mod_audio: 'Voice', mod_vision: 'Face',
    more_input: 'Please give a little more (a longer message, clearer voice, or a well-lit face).', disagree: 'Different sources point in different directions.',
    not_a_diagnosis: 'This is not a medical diagnosis. If you are worried, please talk to a mental-health professional.',
    helpline: 'Helpline (Pakistan): {number}', delete_data: 'Delete my data', deleted: 'Your data was deleted.', settings: 'Settings',
    err_mic: 'Could not use the microphone. Please allow microphone access.', err_camera: 'Could not use the camera. Please allow camera access.',
    kept_files: 'Your files were kept for evaluation because you agreed.',
  },
  ur: {
    app_title: 'مائنڈ کیئر', tagline: 'اپنے احساسات جانچنے کی ایک محفوظ جگہ',
    consent_title: 'آپ کی رضامندی',
    consent_body: 'آپ کی تحریر، آواز یا تصویر تجزیے کے لیے مائنڈ کیئر سرور پر بھیجی جاتی ہے۔ چیٹ کے جوابات کے لیے بیرونی اے آئی سروس استعمال ہو سکتی ہے۔ یہ ایپ صرف ابتدائی جانچ میں مدد دیتی ہے، طبی تشخیص نہیں کرتی۔',
    consent_keep: 'میری فائلیں سسٹم کی جانچ کے لیے محفوظ رکھنے کی اجازت ہے (اختیاری)', accept: 'مجھے منظور ہے — آگے بڑھیں',
    tab_text: 'تحریر', tab_voice: 'آواز', tab_camera: 'کیمرہ',
    placeholder: 'اپنے احساسات یہاں لکھیں…', analyze: 'تجزیہ کریں', analysing: 'تجزیہ جاری ہے…',
    record: 'ریکارڈ کریں', stop: 'روکیں', recording: 'ریکارڈنگ جاری ہے…', capture: 'تصویر لیں', voice_hint: 'اردو یا انگریزی میں پانچ سے تیس سیکنڈ بولیں۔',
    result_title: 'نتیجہ', confidence: 'اعتماد: {pct}٪', used: 'استعمال شدہ ذرائع',
    state_normal: 'پرسکون / معمول', state_happy: 'خوشگوار', state_sad: 'اداسی', state_angry: 'غصہ', state_frustrated: 'جھنجھلاہٹ',
    state_anxious: 'گھبراہٹ / بے چینی', state_crisis: 'آپ کو اس وقت مدد کی ضرورت ہو سکتی ہے', state_uncertain: 'یقین سے کچھ نہیں کہا جا سکتا',
    mod_text: 'تحریر', mod_audio: 'آواز', mod_vision: 'چہرہ',
    more_input: 'براہِ کرم کچھ مزید معلومات دیں (لمبی تحریر، صاف آواز یا روشن جگہ پر چہرہ)۔', disagree: 'مختلف ذرائع کے نتائج میں فرق ہے۔',
    not_a_diagnosis: 'یہ طبی تشخیص نہیں ہے۔ اگر آپ فکرمند ہیں تو کسی ماہرِ نفسیات سے رابطہ کریں۔',
    helpline: 'ہیلپ لائن (پاکستان): {number}', delete_data: 'میرا ڈیٹا حذف کریں', deleted: 'آپ کا ڈیٹا حذف کر دیا گیا۔', settings: 'ترتیبات',
    err_mic: 'مائیکروفون استعمال نہیں ہو سکا۔ براہِ کرم اجازت دیں۔', err_camera: 'کیمرہ استعمال نہیں ہو سکا۔ براہِ کرم اجازت دیں۔',
    kept_files: 'آپ کی اجازت کی وجہ سے آپ کی فائلیں جانچ کے لیے محفوظ رکھی گئیں۔',
  },
};

export const dirOf = (lang) => (LANGS[lang] || LANGS.en).dir;
export function t(lang, key, vars) {
  const s = (STRINGS[lang] && STRINGS[lang][key]) || STRINGS.en[key] || key;
  return vars ? s.replace(/\{(\w+)\}/g, (_, k) => (vars[k] !== undefined ? vars[k] : '')) : s;
}
