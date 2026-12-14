import fs from 'node:fs/promises';
import path from 'node:path';

export async function loadLocales(window, staticRoot) {
  const html = await fs.readFile(path.join(staticRoot, 'index.html'), 'utf8');
  for (const [, file] of html.matchAll(/src="\/static\/(i18n[^"/]*\.js)"/g)) {
    window.eval(await fs.readFile(path.join(staticRoot, file), 'utf8'));
  }
}
