# Doodle Duel
You draw, the model guesses live, and it says when it doesn't know.

    pip install -r requirements.txt
    python train.py   # downloads data, trains, saves cnn.pt and config.json
    python app.py     # open the local link

Data: Google's Quick, Draw! dataset (CC BY 4.0).

## Results (fill in from your run)
| Metric | Value |
|---|---|
| NumPy network test accuracy | |
| CNN test accuracy | |
| Unknown drawings rejected | |
| AUROC known vs unknown | |

## Interview questions
1. Why does the CNN beat the dense network?
2. What do dropout and the validation set each do?
3. Why can a softmax model be confident about something it never saw?
4. What does the threshold trade off? Why is it not chosen on test data?
5. Which two classes get confused most, and why?
6. Why might your drawings differ from the dataset's?

## Share it and collect data
`python app.py` prints a public `gradio.live` link (valid up to 1 week; your PC must stay on).
Visits and results are saved to `events.csv`. See them with `python stats.py`.

## Permanent website (free, GitHub Pages)
1. `python train.py`, then `python export.py`.
2. Create a Google Sheet, add `sheet.gs` (see its comments), and paste the web app URL into `SHEET_URL` in `web/index.html`.
3. Test: open `web/index.html` in your browser.
4. Create a new public GitHub repo and upload the *contents* of `web/` (index.html, cnn.js, model.js).
5. Repo Settings > Pages > Deploy from a branch > main, / (root) > Save.

Accuracy in the Sheet: `=AVERAGEIF(C:C,"round",G:G)`  Visits: `=COUNTIF(C:C,"visit")`

## Daily 3, streaks and challenges
- Everyone gets the same 3 words each day (day #1 = 11 Dec 2026, UTC), 20 seconds each. A correct guess scores 50 to 100 depending on time left.
- Streak, today's result and drawings are saved in the browser (localStorage).
- "Challenge a friend" copies a link like `#d=12~Mariam~100-0-70` with your scores; your friend plays the same words and sees who won.
- The result card (PNG) is drawn in the browser; the X button opens a prefilled post and you attach the image.
- Sheet events: `visit`, `round`, `practice`, `daily` (target = day, guess = total score, correct = wins), `share`.
