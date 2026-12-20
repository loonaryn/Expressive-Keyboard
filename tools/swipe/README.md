# Russian neural swipe for Expressive Keyboard

`NstSwipe.kt` adds a Russian-only glide decoder based on
[proshian/neural-swipe-keyboard-android](https://github.com/proshian/neural-swipe-keyboard-android)
(MIT, see `LICENSE.nst-android.txt`).

Assets in `app/src/main/assets/swipe_nst/`:

- `ru_default.pte` — ExecuTorch XNNPACK transformer model (from the upstream repo, unchanged)
- `layout_ru.json`, `word_ru.json`, `keyboard_ru.json` — model layout / tokenizers (from upstream)
- `trie_ru.bin` — compact CSR dictionary trie (see `build_trie.py`)

`trie_ru.bin` contains all word forms from upstream's `voc.txt` (~503k) plus the
frequent words from Expressive Keyboard's `ru.txt` (normalized `ё → е`), built
by `build_trie.py`:

```sh
python3 tools/swipe/build_trie.py --voc /path/to/neural-swipe-keyboard-android/app/src/main/assets/logitProcessorResources/voc.txt
```

Other languages keep using Expressive Keyboard's original glide decoder.
Upstream's 170 MB serialized Kotlin trie is intentionally not used.
