import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const licenseFiles = [
  'vendor/LICENSE',
  'node_modules/react/LICENSE',
  'node_modules/react-dom/LICENSE',
  'node_modules/scheduler/LICENSE',
];
const licenses = await Promise.all(licenseFiles.map(async (file) => {
  const source = await readFile(new URL(file, import.meta.url), 'utf8');
  return source.trim().replace(/\r\n/g, '\n');
}));

await build({
  absWorkingDir: fileURLToPath(new URL('.', import.meta.url)),
  entryPoints: ['portfolio-glass.jsx'],
  outfile: '../../docs/assets/portfolio-liquid-glass.js',
  bundle: true,
  format: 'esm',
  jsx: 'automatic',
  minify: true,
  target: 'es2020',
  banner: { js: '/*\n' + [...new Set(licenses)].join('\n\n') + '\n*/' },
});
