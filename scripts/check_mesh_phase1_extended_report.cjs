/* Browser checks for the generated static report, including real decoded pixels. */
const {chromium} = require('playwright');
const fs = require('node:fs');
const path = require('node:path');

async function main() {
  const url = process.argv[2];
  const output = process.argv[3];
  if (!url || !output) throw new Error('Expected report URL and screenshot output directory');
  fs.mkdirSync(output, {recursive: true});
  const browser = await chromium.launch({headless: true,
    executablePath: process.env.CHROMIUM_PATH,
    args: ['--no-sandbox', '--disable-gpu']});
  const results = [];
  try {
    for (const [name, viewport] of [['desktop', {width: 1440, height: 1080}],
                                    ['mobile', {width: 390, height: 844}]]) {
      const page = await browser.newPage({viewport});
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      const response = await page.goto(url);
      if (response.status() !== 200) throw new Error('Report HTTP status: ' + response.status());
      await page.waitForFunction(() => [...document.querySelectorAll('video')].every(v => v.readyState >= 2));
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
      if (overflow) throw new Error(name + ': page has horizontal overflow');
      const pixels = await page.evaluate(() => [...document.querySelectorAll('video')].map(video => {
        const canvas = document.createElement('canvas');
        canvas.width = video.videoWidth; canvas.height = video.videoHeight;
        const context = canvas.getContext('2d'); context.drawImage(video, 0, 0);
        const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
        let foreground = 0, sum = 0;
        for (let i = 0; i < rgba.length; i += 4) {
          if (rgba[i] + rgba[i+1] + rgba[i+2] > 10) foreground++;
          sum += rgba[i] + rgba[i+1] + rgba[i+2];
        }
        return {width: canvas.width, height: canvas.height, foreground, sum};
      }));
      if (pixels.some(p => p.width === 0 || p.foreground < 30)) throw new Error(name + ': blank video');
      await page.click('#play');
      await page.waitForTimeout(900);
      const playing = await page.evaluate(() => [...document.querySelectorAll('video')]
        .map(v => ({paused: v.paused, time: v.currentTime})));
      if (playing.some(v => v.paused || v.time < .2)) throw new Error(name + ': play together did not start all videos');
      if (Math.max(...playing.map(v => v.time)) - Math.min(...playing.map(v => v.time)) > .35)
        throw new Error(name + ': videos are not synchronized');
      await page.click('#pause');
      if (!(await page.evaluate(() => [...document.querySelectorAll('video')].every(v => v.paused))))
        throw new Error(name + ': pause failed');
      const initialCount = await page.locator('video').count();
      await page.locator('#conditions input').first().uncheck();
      if (await page.locator('video').count() !== initialCount - 1) throw new Error(name + ': checkbox did not hide condition');
      await page.locator('#conditions input').first().check();
      const has1000 = await page.locator('#step option[value="1000"]').count();
      if (has1000) {
        await page.selectOption('#step', '1000');
        const sources = await page.locator('video').evaluateAll(elements => elements.map(v => v.getAttribute('src')));
        if (sources.some(src => !src.includes('/gray/') && !src.includes('/step1000/')))
          throw new Error(name + ': wrong checkpoint video after selection');
        const last = await page.locator('#step option').last().getAttribute('value');
        await page.selectOption('#step', last);
      }
      await page.selectOption('#clip', '1');
      await page.waitForFunction(() => [...document.querySelectorAll('video')].every(v => v.readyState >= 2));
      await page.click('#reset');
      await page.waitForTimeout(400);
      await page.click('#pause');
      if (await page.locator('#play-error').textContent()) throw new Error(name + ': playback error');
      await page.screenshot({path: path.join(output, name + '.png'), fullPage: true});
      if (errors.length) throw new Error(name + ': ' + errors.join('; '));
      results.push({name, videos: initialCount, playing, pixels, horizontalOverflow: overflow, errors});
      await page.close();
    }
    fs.writeFileSync(path.join(output, 'browser_checks.json'), JSON.stringify(results, null, 2));
    console.log(JSON.stringify(results, null, 2));
  } finally { await browser.close(); }
}
main().catch(error => {console.error(error); process.exitCode = 1;});
