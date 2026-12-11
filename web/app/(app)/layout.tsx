import { Suspense } from "react";
import { AppSidebar, SidebarView } from "@/components/shell/app-sidebar";

export default function AppLayout({ children }: LayoutProps<"/">) {
  return (
    <div className="min-h-screen bg-page lg:flex">
      <Suspense fallback={<SidebarView pathname={null} />}>
        <AppSidebar />
      </Suspense>
      <main className="min-w-0 flex-1 px-5 py-8 md:px-10 md:py-10">
        <div className="mx-auto max-w-[1440px]">{children}</div>
      </main>
    </div>
  );
}
