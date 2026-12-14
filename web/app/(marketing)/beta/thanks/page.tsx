import type { Metadata } from "next";
import Link from "next/link";
import { Button } from "@/components/ui/button";

export const metadata: Metadata = { title: "You're on the list", robots: { index: false } };

export default function ThanksPage() {
  return (
    <section className="mx-auto max-w-3xl px-6 py-20 lg:px-10">
      <h1 className="text-4xl font-bold tracking-tight text-ink">You&apos;re on the list.</h1>
      <p className="mt-4 text-lg leading-relaxed text-ink-2">
        Thanks for your answers. We&apos;ll email you when the beta opens; the first 20 beta testers get Pro free for life. Signed up
        twice? Your latest answers replace the earlier ones.
      </p>
      <div className="mt-8 rounded-2xl border border-brand-line bg-brand-tint p-6">
        <h2 className="text-xl font-semibold text-ink">While you wait: what does your GPU cost to run?</h2>
        <p className="mt-2 text-[15px] leading-relaxed text-ink-2">
          Price a job on today&apos;s live Agile prices for your region, and see what the cheapest hours would have saved over the last 30
          days.
        </p>
        <Button asChild className="mt-5 h-12 px-6 text-base">
          <Link href="/calculator">Open the calculator</Link>
        </Button>
      </div>
      <p className="mt-6 text-[15px] text-ink-2">
        Changed your mind?{" "}
        <Link href="/privacy#your-rights" className="font-semibold text-brand hover:underline">
          Ask us to delete your sign-up
        </Link>
        .
      </p>
    </section>
  );
}
