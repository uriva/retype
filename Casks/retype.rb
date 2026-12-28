cask "retype" do
  arch arm: "arm64", intel: "x64"

  version "0.3.26"
  sha256 arm:   "753e490c7723906f7af5b0001f522b00a77f4df13c1db5f14e746d4ea07545a1",
         intel: "0689720735c41bf31f9d98c3bf75fb6a06f2623184b84845bf2a64906e0909fb"

  url "https://github.com/uriva/retype/releases/download/v#{version}/Retype-v#{version}-macos-#{arch}.dmg"
  name "Retype"
  desc "100% local desktop autocorrect and automatic keyboard language switcher"
  homepage "https://retype.uriv.me/"

  livecheck do
    url :url
    strategy :github_latest
  end

  depends_on macos: ">= :monterey"

  app "Retype.app"
  binary "#{appdir}/Retype.app/Contents/MacOS/Retype", target: "retype"

  uninstall quit:      "me.uriv.retype",
            launchctl: "me.uriv.retype"

  zap trash: [
    "~/.config/retype",
    "~/Library/LaunchAgents/me.uriv.retype.plist",
  ]

  caveats <<~EOS
    Retype is currently unsigned. If macOS blocks first launch, run:
      xattr -cr /Applications/Retype.app
    (or allow it in System Settings -> Privacy & Security -> Allow Anyway).

    You can test it offline before granting Accessibility permission:
      retype test "definately wroks teh akuo"

    Then grant Accessibility permission when prompted so Retype can fix typos
    and switch layouts locally.
  EOS
end
