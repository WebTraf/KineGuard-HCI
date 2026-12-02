# Publishing KineGuard on Vercel (free Hobby plan)

First time
1. Create a free account at https://vercel.com/signup (Hobby plan).
2. In a terminal, log in (opens your browser to confirm):
   npx --yes vercel@50.44.0 login

Publish / update (run from the project folder)
   ./deploy/deploy_vercel.sh

The first run creates a Vercel project called "kineguard"; the live address is printed at the end
(usually https://kineguard.vercel.app or similar). Every later run updates the same site.

Notes
- The first visit after the site has been idle takes a few seconds while the model loads.
- Accounts people create are stored temporarily and reset when the server goes idle.
  "Continue with demo account" always works.
