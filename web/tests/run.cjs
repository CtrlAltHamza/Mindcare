// node web/tests/run.cjs   (needs: npm i -D esbuild react react-dom)
const { build } = require('esbuild');
const { spawnSync } = require('node:child_process');
const path = require('node:path');
const out = path.join(__dirname, '.out', 'render.test.cjs');
build({ entryPoints: [path.join(__dirname, 'render.test.jsx')], bundle: true, platform: 'node', format: 'cjs', jsx: 'automatic',
  loader: { '.js': 'jsx' }, outfile: out, logLevel: 'error', nodePaths: (process.env.NODE_PATH || '').split(path.delimiter).filter(Boolean) })
  .then(() => process.exit(spawnSync(process.execPath, [out], { stdio: 'inherit' }).status))
  .catch(() => process.exit(1));
