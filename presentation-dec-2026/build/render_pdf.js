// Renders handout.html to ../Handout.pdf (A4) with Chromium (Playwright).
const { chromium } = require("playwright");
const path = require("path");
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto("file://" + path.resolve(__dirname, "handout.html"));
  await page.pdf({ path: path.resolve(__dirname, "..", "Handout.pdf"), format: "A4", printBackground: true, margin: { top: "14mm", bottom: "14mm", left: "14mm", right: "14mm" }, displayHeaderFooter: true, headerTemplate: "<span></span>", footerTemplate: '<div style="font-size:8px;color:#5B6B75;width:100%;text-align:center;font-family:Carlito,sans-serif">Verifier-guided Arabic poetry generation  |  December 2026  |  page <span class="pageNumber"></span> of <span class="totalPages"></span></div>' });
  await browser.close();
})();
