import { createFileRoute } from "@tanstack/react-router"
import { CameraView } from "@/components/CameraView"

export const Route = createFileRoute("/")({ component: App })

function App() {
  return (
    <div className="flex min-h-svh p-6">
      <CameraView />
    </div>
  )
}
