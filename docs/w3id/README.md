# Registering https://w3id.org/causalway/

The `cw:` vocabulary and every IRI CausalWay mints live under `https://w3id.org/causalway/`.
w3id.org only forwards: the redirect rules are in [.htaccess](.htaccess) and take effect once
they are merged into the w3id.org repository.

1. Fork https://github.com/perma-id/w3id.org.
2. Add the folder `causalway/` with
   - `.htaccess`: a copy of [.htaccess](.htaccess);
   - `README.md`: one line on what the namespace is, plus the maintainers' GitHub accounts
     (w3id.org requires at least one contact who can approve later changes).
3. Open a pull request titled "Add causalway". w3id.org maintainers usually merge within days.
4. Check:
   ```bash
   curl -sI -H 'Accept: text/turtle' https://w3id.org/causalway/CausalGraph | grep -i location
   curl -sI https://w3id.org/causalway/CausalGraph | grep -i location
   ```

The Turtle target is the `main` branch's `causalway/ontology.ttl`. It is regenerated from
`causalway/vocab.py` by `python -m causalway.vocab`. To point at a tagged release or a
documentation site instead, change both copies of `.htaccess`. No IRI changes.
