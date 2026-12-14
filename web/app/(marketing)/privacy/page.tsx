import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = { title: "Privacy notice" };

const CONTACT = "sufiyanrehman83@gmail.com";

function Section({ id, title, children }: { id?: string; title: string; children: React.ReactNode }) {
  return (
    <section id={id} className="scroll-mt-24 border-t border-line pt-8">
      <h2 className="text-2xl font-semibold tracking-tight text-ink">{title}</h2>
      <div className="mt-3 space-y-3 text-base leading-relaxed text-ink">{children}</div>
    </section>
  );
}

const Mail = () => (
  <a href={`mailto:${CONTACT}`} className="font-semibold text-brand hover:underline">
    {CONTACT}
  </a>
);

export default function PrivacyPage() {
  return (
    <article className="mx-auto max-w-3xl px-6 py-12 lg:px-10 lg:py-16">
      <h1 className="text-4xl font-bold tracking-tight text-ink">Privacy notice</h1>
      <p className="mt-3 text-[15px] text-ink-2">Last updated 14 December 2026</p>
      <p className="mt-6 text-lg leading-relaxed text-ink-2">
        This notice covers the CAML-TC website, including the beta waitlist. In short: we keep your email and answers only to run the
        beta, we never sell them, and you can have them deleted whenever you like.
      </p>

      <div className="mt-10 space-y-8">
        <Section title="Who is responsible">
          <p>
            The data controller is Sufiyan Ul Rehman, who runs CAML-TC. For anything about your data, email <Mail />.
          </p>
        </Section>

        <Section title="What we collect">
          <p>When you join the beta waitlist:</p>
          <ul className="list-disc space-y-1.5 pl-6">
            <li>your email address;</li>
            <li>your answers to the four questions: your GPUs, your electricity tariff, roughly what your GPUs add to your bill, and whether you would pay;</li>
            <li>when you gave consent;</li>
            <li>
              a keyed hash of your IP address, used only to limit repeated sign-ups from one connection. We never store the IP address
              itself, and the hash cannot be used to look it up.
            </li>
          </ul>
          <p>
            The GPU cost calculator stores nothing: your inputs stay in the page address, and prices are fetched from Octopus Energy
            without any information about you.
          </p>
        </Section>

        <Section title="Website analytics">
          <p>
            We use Vercel Web Analytics to count visits to our public pages, and two events: when the calculator is used (with the
            tariff type picked) and when someone joins the waitlist (with no answers or email). It sets no cookies, and it does not
            identify you: visits are counted with a short-lived anonymous identifier that Vercel discards within a day. We only ever see
            totals.
          </p>
        </Section>

        <Section title="Why we use it">
          <ul className="list-disc space-y-1.5 pl-6">
            <li>To email you about the beta: when it opens, and to ask whether you would like a short call about how you run your GPUs.</li>
            <li>To decide what to build, by looking at the answers across everyone who signs up.</li>
          </ul>
          <p>No newsletters, no advertising, and no automated decisions about you.</p>
        </Section>

        <Section title="Lawful basis">
          <p>
            Consent (UK GDPR Article 6(1)(a)): you tick the box on the form. You can withdraw consent at any time by emailing <Mail />;
            we then delete your sign-up.
          </p>
        </Section>

        <Section title="Who else sees it">
          <p>
            Nobody else uses your data. It is stored with service providers that host CAML-TC on our behalf: Vercel (the website) and Neon
            (the database). They process it only on our instructions.
          </p>
          <p className="font-semibold">We never sell your data, and never share it with anyone for their own marketing.</p>
        </Section>

        <Section title="How long we keep it">
          <p>
            We delete sign-ups 12 months after the beta ends, or sooner if you ask. Signing up again with the same email replaces your
            earlier answers rather than adding a second copy.
          </p>
        </Section>

        <Section id="your-rights" title="Your rights, and how to delete your data">
          <p>
            You can ask for a copy of your data, ask us to correct it, or ask us to delete it. Email <Mail /> from the address you
            signed up with and say what you would like. We reply within one month and confirm once your data is deleted.
          </p>
        </Section>

        <Section title="Complaints">
          <p>
            If you are unhappy with how we handle your data, please tell us first at <Mail />. You also have the right to complain to the
            Information Commissioner&apos;s Office (ICO), the UK data protection regulator:{" "}
            <a href="https://ico.org.uk/make-a-complaint/" className="font-semibold text-brand hover:underline" rel="noopener noreferrer">
              ico.org.uk/make-a-complaint
            </a>
            .
          </p>
        </Section>

        <p className="border-t border-line pt-8 text-[15px] text-ink-2">
          <Link href="/beta" className="font-semibold text-brand hover:underline">
            Back to the beta sign-up
          </Link>
        </p>
      </div>
    </article>
  );
}
