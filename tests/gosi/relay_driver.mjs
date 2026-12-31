// Runs the browser's own relay (demo/ws/wittify-relay.js) outside a browser: events in on stdin, out on stdout.
import { createInterface } from "node:readline";
import { WittifyRelay } from "../../demo/ws/wittify-relay.js";

const relay = new WittifyRelay((event) => console.log(JSON.stringify(event)));
createInterface({ input: process.stdin })
  .on("line", (line) => relay.handle(JSON.parse(line)) || console.error("not for the relay:", line))
  .on("close", () => process.exit(0));
