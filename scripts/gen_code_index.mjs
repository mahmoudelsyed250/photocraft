import fs from 'fs';
import path from 'path';

const root = process.cwd();
const cratesDir = path.join(root, 'crates');
const treeOut = path.join(root, 'plan', 'split_out', 'REPO_TREE.txt');
const idxDir = path.join(root, 'plan', 'code_index');
fs.mkdirSync(path.dirname(treeOut), { recursive: true });
fs.mkdirSync(idxDir, { recursive: true });

const skipDir = new Set(['tests', 'examples', 'benches', 'fuzz', 'target']);
const symRe = /^\s*(pub(?:\([^)]*\))?\s+(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|type)\s+[A-Za-z0-9_]+[^\n{;]*)/;

function walk(dir, out) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (e.isDirectory()) {
      if (!skipDir.has(e.name)) walk(path.join(dir, e.name), out);
    } else if (e.name.endsWith('.rs') && !e.name.endsWith('_tests.rs') && e.name !== 'tests.rs') {
      out.push(path.join(dir, e.name));
    }
  }
}

const allTree = [];
for (const c of fs.readdirSync(cratesDir, { withFileTypes: true }).filter(d => d.isDirectory()).sort((a, b) => a.name.localeCompare(b.name))) {
  const srcDir = path.join(cratesDir, c.name, 'src');
  if (!fs.existsSync(srcDir)) continue;
  const files = [];
  walk(srcDir, files);
  files.sort();
  const lines = [`# Crate: ${c.name} (${files.length} src files)`];
  for (const f of files) {
    const rel = path.relative(root, f).replace(/\\/g, '/');
    allTree.push(rel);
    const content = fs.readFileSync(f, 'utf8').split(/\r?\n/);
    const syms = [];
    content.forEach((line, i) => {
      const m = line.match(symRe);
      if (m) syms.push(`  L${i + 1}: ${m[1].trim()}`);
    });
    if (syms.length) {
      lines.push(`\n## ${rel}`);
      lines.push(...syms);
    }
  }
  fs.writeFileSync(path.join(idxDir, `${c.name}.txt`), lines.join('\n') + '\n', 'utf8');
}

fs.writeFileSync(treeOut, allTree.join('\n') + '\n', 'utf8');
console.log(`Done! ${allTree.length} production .rs files indexed into plan/code_index/ and REPO_TREE.txt`);
