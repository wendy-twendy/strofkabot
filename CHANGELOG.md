# Changelog

What changed for people using Llumi on the server.

## 2026-12-18

### Llumi's AI
- Answers now come from one newer model, Gemini Helium. Before, Gemini 3.5 Flash answered and separate older models handled history and memory.
- Llumi decides for itself where to look:
  1. the chat on screen;
  2. the server's message history;
  3. the web;
  4. nowhere, if it already knows.

  It only searches when the question needs it.
- History search is much better:
  - it finds who said what and when, in Albanian or English;
  - it can read a whole past conversation, not just a snippet;
  - it answers "first time" and "last time" questions;
  - channel names work without accents, and so do Albanian name forms ("Anës" finds Ana).
- If it can't find something in the history, it says so instead of making it up.
- When it answers from the history, it says roughly when it was said (month and year).
- Meaner and more cunning: a sly jab in every reply, even plain facts (the facts stay right). Roasts only use things people really said.
- `!ask`, @mentions and replies to Llumi work as before, including images and `-nc`.

### New
- `!aistats [days]` (admins): how many questions Llumi answered, how long they took and what they cost.
- When the AI credits run out, a notice is posted in #strofka-bot, at most once a day.

### Removed
- `!qa`: `!ask` and mentions now search the history themselves.
- The memory feature: Llumi no longer saves facts about members. The saved files were kept, not deleted.

### Fixes
- `!rpm` no longer skips months in its monthly rows.
- A prediction that failed to post is tried again, instead of being counted as delivered.
- Cleaned YouTube links (mobile and YouTube Music) keep their timestamp and playlist.
- Long reports and archives are split across messages without breaking their tables.
- Old messages that the bot re-posts can no longer ping people or @everyone.
