function doPost(e) {
  const d = JSON.parse(e.postData.contents);
  const clean = v => String(v === undefined ? "" : v).slice(0, 30).replace(/^[=+\-@]/, "");
  SpreadsheetApp.getActiveSpreadsheet().getSheets()[0].appendRow([new Date()].concat(
    ["session", "event", "target", "guess", "confidence", "correct"].map(k => clean(d[k]))));
  return ContentService.createTextOutput("ok");
}
