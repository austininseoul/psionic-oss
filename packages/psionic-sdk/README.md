# psionic-sdk

Zero-dependency TypeScript and JavaScript SDK for [Psionic](https://psionic.sh/docs/) long-term AI agent memory.

## Install

```bash
npm install psionic-sdk
```

## Quickstart

```js
import { PsionicClient } from "psionic-sdk";

const psionic = new PsionicClient({ apiKey: process.env.PSIONIC_API_KEY });

await psionic.retain({
  ref: "deploy-target",
  title: "Production deploy target",
  content: "Production runs on Cloudflare Workers + D1 in account primary.",
  tags: ["infra", "deploy"],
});

const result = await psionic.recall({
  query: "Where does production run?",
  limit: 5,
});

console.log(result.prompt_block);
```

## License

MIT
