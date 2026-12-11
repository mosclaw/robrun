# Rob Run calculator

A fan-made calculator for the game Rob Run: a Federal Raid countdown, Lenny's shipments tree (all 171 shipments, coloured by class), base items with black-market prices, the jail time the raid gives you, and what you drop when killed or arrested.

It's one static page (`index.html`), served with GitHub Pages. Everything you mark or upload is saved in your own browser only.

Not affiliated with Kefir. Shipment, price and formula data from the community calculator [robruncalc.com](https://robruncalc.com/en/shipments/) (5 December 2026). The game is in early access, so check numbers in game.

## Reading jail time from a screenshot

The Prison section can read your jail time from a game screenshot. It tries Chrome's built-in AI (Gemini Nano, where the browser offers it) and otherwise uses [Tesseract.js](https://github.com/naptha/tesseract.js) (Apache-2.0, see `ocr/LICENSE.txt`), which runs entirely in the browser: screenshots never leave your device. The English language data is shipped as `ocr/eng-data.js`.
