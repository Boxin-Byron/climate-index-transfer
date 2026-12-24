// Build an editable PowerPoint. The shared Python loader only reads local files.
import { execFileSync } from 'node:child_process';
import { mkdir, readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const here = dirname(fileURLToPath(import.meta.url));
const { values } = parseArgs({ options: {
  config: { type: 'string' }, results: { type: 'string' }, out: { type: 'string' },
  'methods-only': { type: 'boolean' }, help: { type: 'boolean' },
} });
if (values.help) {
  console.log('node build_deck.mjs [--config FILE] [--results DIR | --methods-only] [--out DIR]');
  process.exit(0);
}
const PptxGenJS = createRequire(import.meta.url)('pptxgenjs');
const args = ['-B', join(here, 'prep_speech.py'), '--context'];
for (const name of ['config', 'results']) if (values[name]) args.push('--' + name, values[name]);
if (values['methods-only']) args.push('--methods-only');
const cfg = JSON.parse(execFileSync(process.env.PYTHON || 'python', args, { encoding: 'utf8' }));
const out = resolve(values.out || join(here, 'build'));
const ppt = new PptxGenJS();
ppt.layout = 'LAYOUT_WIDE';
ppt.author = ppt.company = '';
ppt.title = cfg.slides[0].title;
ppt.subject = cfg.slides[0].subtitle;
ppt.theme = { headFontFace: cfg.font, bodyFontFace: cfg.font, lang: 'zh-CN' };
const ink = '182635', accent = '8D1826', muted = '43596A', blue = '245487';
const font = { fontFace: cfg.font, color: ink, margin: 0, lang: 'zh-CN' };
ppt.defineSlideMaster({
  title: 'RESEARCH',
  background: { color: 'FFFFFF' },
  objects: [{ line: { x: 0.63, y: 1.07, w: 12.07, h: 0, line: { color: accent, width: 1.7 } } }],
  slideNumber: { x: 12.1, y: 7.0, w: 0.58, h: 0.28, fontFace: cfg.font, fontSize: 11,
                 color: muted, align: 'right', margin: 0 },
});

function text(slide, value, x, y, w, h, size, style = {}) {
  slide.addText(value, { ...font, x, y, w, h, fontSize: size, valign: 'middle', ...style });
}
function table(slide, rows, compact) {
  const body = rows.map((row, i) => row.map((cell, j) => ({
    text: cell,
    options: { fill: i ? 'FFFFFF' : 'E8EFF4', bold: !i,
               align: (compact && j) || (rows[0][j] === '每季样本数') ? 'right' : 'left' },
  })));
  const pos = compact ? { x: 8.02, y: 2.24, w: 4.65, colW: [1.5, 1.34, 1.81], rowH: 0.55 }
                      : { x: 0.66, y: 2.28, w: 12, colW: [2.08, 3.43, 6.49], rowH: 0.92 };
  slide.addTable(body, { ...font, ...pos, fontSize: compact ? 15 : 18, autoPage: false,
    margin: [0.06, 0.09, 0.06, 0.09], valign: 'middle',
    border: { type: 'solid', pt: 0.6, color: 'B4C2CA' } });
}
function chart(slide, spec) {
  const lines = Object.entries(spec.series).map(([name, values]) => ({ name, values, labels: spec.labels }));
  slide.addChart(ppt.ChartType.line, lines, {
    x: 0.54, y: 2.04, w: 7.15, h: 4.55,
    chartColors: [blue, accent, '697777'], showLegend: true, legendPos: 't',
    catAxisLabelFontFace: cfg.font, catAxisLabelFontSize: 11.5, catAxisLabelColor: ink,
    catAxisLabelFrequency: Math.ceil(spec.labels.length / 12), catAxisLabelRotate: 0,
    valAxisLabelFontFace: cfg.font, valAxisLabelFontSize: 12, valAxisLabelColor: ink,
    showCatAxisTitle: true, catAxisTitle: spec.axes[0], catAxisTitleFontSize: 14,
    catAxisTitleFontFace: cfg.font, showValAxisTitle: true, valAxisTitle: spec.axes[1],
    valAxisTitleFontSize: 14, valAxisTitleFontFace: cfg.font, valAxisCrossAt: 'min',
    legendFontFace: cfg.font, legendFontSize: 13, legendColor: ink,
    lineSize: 2.3, lineDataSymbol: spec.labels.length <= 12 ? 'circle' : 'none',
    lineDataSymbolSize: 4, showLine: true, showValue: false,
  });
  table(slide, spec.comparison, true);
  text(slide, spec.fact, 8.05, 4.67, 4.63, 1.87, 17, { valign: 'top' });
}
async function sections(slide, spec) {
  let inset = false;
  if (spec.image) {
    const data = await readFile(spec.image.file);
    if (data.length < 24 || data.toString('hex', 0, 8) !== '89504e470d0a1a0a') {
      throw new Error('Expected a PNG image');
    }
    const width = data.readUInt32BE(16), height = data.readUInt32BE(20);
    if (!width || !height) throw new Error('Invalid PNG dimensions');
    const scale = Math.min(5.65 / width, 4.2 / height);
    const w = width * scale, h = height * scale;
    slide.addImage({ data: 'data:image/png;base64,' + data.toString('base64'), altText: spec.image.alt,
                     x: 0.66 + (5.65 - w) / 2, y: 2.15 + (4.2 - h) / 2, w, h });
    inset = true;
  }
  spec.sections.forEach(([heading, body], i) => {
    const x = inset ? 6.72 : 0.66 + i * 6.3, y = inset ? 2.13 + i * 2.22 : 2.56;
    text(slide, heading, x, y, 5.73, 0.49, 22, { bold: true, color: accent, objectName: 'Panel heading' });
    text(slide, body, x, y + 0.68, 5.73, inset ? 1.43 : 2.55, inset ? 17 : 20, { valign: 'top' });
  });
}
for (const spec of cfg.slides) {
  const cover = spec.id === 'cover';
  const slide = ppt.addSlide(cover ? {} : { masterName: 'RESEARCH' });
  if (cover) {
    text(slide, spec.title, 0.61, 2.49, 12.11, 1.13, 42, { bold: true, align: 'center', objectName: 'Title' });
    text(slide, spec.subtitle, 0.72, 3.92, 11.89, 0.74, 23,
         { align: 'center', color: accent, objectName: 'Subtitle' });
  } else {
    text(slide, spec.title, 0.63, 0.19, 12.07, 0.78, 30, { bold: true, objectName: 'Title' });
    text(slide, spec.subtitle, 0.66, 1.26, 12, 0.59, 19, { color: muted, objectName: 'Subtitle' });
    if (spec.series) chart(slide, spec);
    else if (spec.table) table(slide, spec.table, false);
    else await sections(slide, spec);
    const footer = spec.evidence || spec.sources[0]?.split('https://')[0].trim();
    if (footer) text(slide, footer, 0.66, 6.96, 11.18, 0.35, 10.5, { color: muted, italic: true });
  }
  slide.addNotes([spec.notes, ...spec.sources].join('\n\n'));
}
await mkdir(out, { recursive: true });
const filename = cfg.basename + '.pptx';
await ppt.writeFile({ fileName: join(out, filename), compression: true });
console.log(filename);
