# Registering https://w3id.org/causalway/

The `cw:` vocabulary and every IRI CausalWay mints live under `https://w3id.org/causalway/`.
w3id.org only forwards: the redirect rules are in [.htaccess](.htaccess), a verbatim copy of
`ids/causalway/.htaccess` in the w3id.org repository (registered by
https://github.com/perma-id/w3id.org/pull/7467, merged 2026-12-09). Maintainer: @jason-huanghao.

1. Fork https://github.com/perma-id/w3id.org.
2. Add the folder `ids/causalway/` with (no `Options` directives; w3id.org rejects them)
   - `.htaccess`: a copy of [.htaccess](.htaccess);
   - `README.md`: one line on what the namespace is, plus the maintainers' GitHub accounts
     (w3id.org requires at least one contact who can approve later changes).
3. Run `node tools/check/bin/w3id-check.js ids/causalway` in the w3id.org clone, then open a
   pull request named `causalway: <what changes>` (the w3id.org PR template's convention).
   w3id.org maintainers usually merge within days.
4. Check:
   ```bash
   curl -sI -H 'Accept: text/turtle' https://w3id.org/causalway/CausalGraph | grep -i location
   curl -sI https://w3id.org/causalway/CausalGraph | grep -i location
   ```

The Turtle target is the `main` branch's `causalway/ontology.ttl`, which is regenerated from
`causalway/vocab.py` by `python -m causalway.vocab`. It is served through jsDelivr
(`cdn.jsdelivr.net/gh/SDM-TIB/CausalWay@main/...`) because jsDelivr sends `text/turtle`, while
`raw.githubusercontent.com` sends `text/plain`. jsDelivr caches a branch for up to ~12 hours.
To point at a tagged release or a documentation site instead, change both copies of
`.htaccess`. No IRI changes.
