function doPost(e) {
  const d = JSON.parse(e.postData.contents);
  const clean = (v, n) => String(v === undefined ? "" : v).slice(0, n || 30).replace(/^[=+\-@]/, "");
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  if (d.event === "drawing") {
    if (!/^[A-Za-z0-9+\/=]{1048}$/.test(String(d.px))) return ContentService.createTextOutput("bad");
    const sh = ss.getSheetByName("drawings") || ss.insertSheet("drawings");
    sh.appendRow([new Date(), clean(d.session), clean(d.target), clean(d.guess), clean(d.confidence),
      clean(d.correct), clean(d.model), clean(d.extra, 120), d.px]);
  } else {
    ss.getSheets()[0].appendRow([new Date()].concat(
      ["session", "event", "target", "guess", "confidence", "correct"].map(k => clean(d[k]))).concat(clean(d.extra, 120)));
  }
  return ContentService.createTextOutput("ok");
}
