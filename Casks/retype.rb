cask "retype" do
  arch arm: "arm64", intel: "x64"

  version "0.3.24"
  sha256 arm:   "7974d1151de08c6ade49942769b170ecc96872234e8931cd71c78bce6bf6657c",
         intel: "7fb1cce5149cff7dc77ac46d67f6dad37cc42b15ff1ccba8d2d9003162aa80c2"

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
    Because early releases are not yet Apple-notarized, macOS may ask you to allow
    Retype on first launch:
      System Settings -> Privacy & Security -> Allow Anyway
    (or run: xattr -cr /Applications/Retype.app)

    Then grant Accessibility permission when prompted so Retype can watch and fix
    keystrokes locally.
  EOS
end
