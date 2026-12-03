import { describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/** The packages the package.json of this package names, by section. */
const manifest = JSON.parse(
  fs.readFileSync(new URL('../package.json', import.meta.url), 'utf8'),
) as Record<string, Record<string, string> | undefined>;

describe('the package', () => {
  test('[llm-t306] never depends on @leyyo/app-infra, in no section and no import', () => {
    for (const section of [
      'dependencies',
      'peerDependencies',
      'optionalDependencies',
      'devDependencies',
    ]) {
      assert.equal(manifest[section]?.['@leyyo/app-infra'], undefined, section);
    }
    const src = fileURLToPath(new URL('../src', import.meta.url));
    for (const file of fs
      .readdirSync(src, { recursive: true, encoding: 'utf8' })
      .filter((f) => f.endsWith('.ts'))) {
      const text = fs.readFileSync(path.join(src, file), 'utf8');
      assert.ok(!/['"]@leyyo\/app-infra['"/]/.test(text), file);
    }
  });
});
