import { PublicShell } from "@/components/shell/public-shell";

export default function MarketingLayout({ children }: LayoutProps<"/">) {
  return <PublicShell>{children}</PublicShell>;
}
